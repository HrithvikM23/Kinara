//! Local TCP BoneStream server matching `ref/mocap/bone_stream.py` and `rgbmocap_bone_stream.py`.
//!
//! Protocol packet framing: `<u32 length><u8 tag><payload>` where `length = 1 + payload.len()`.
//! Server tags: `'R'` (JSON rig schema), `'S'` (live pose snapshot), `'H'` (bake header),
//! `'D'` (bake frame batch), `'Z'` (bake done), `'F'` (bake error).
//! Client tags: `'V'` (enable selection tracking), `'B'` (request bake), `'A'` (detach actor).

use anyhow::Result;
use glam::{DVec3, Mat3, Vec3};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};

use crate::inference::models::actor_id_bytes;
use crate::skeleton::{reference_frame, MixamoRig, PoseFrame, BONE_COUNT, Y_TO_Z};

pub const BLENDER_STREAM_PORT: u16 = 49168;
pub const MAX_PACKET_SIZE: usize = 1024 * 1024;
pub const MAX_ACTORS: usize = 128;
pub const MAX_BAKE_FRAMES: usize = 36_000;

#[derive(Debug, Clone, Serialize)]
struct StreamRigSchema<'a> {
    version: u32,
    actor: &'a str,
    name: &'a str,
    slot: u32,
    bones: &'a [(String, i32, [f32; 12], f32)],
    rig_key: &'a str,
    bake: u8,
    selection: u8,
}

#[derive(Debug, Clone, Serialize)]
struct BakeHeader<'a> {
    actor: &'a str,
    rig: &'a str,
    fps: f64,
    frames: usize,
}

/// Precomputed Z-up Blender stream rig (`ref/mocap/bone_stream.py::StreamRig`).
#[derive(Debug, Clone)]
pub struct StreamRig {
    pub rig_key: String,
    pub rig_key_bytes: [u8; 32],
    pub display: [Mat3; BONE_COUNT],
    bones: Vec<(String, i32, [f32; 12], f32)>,
}

impl StreamRig {
    pub fn from_rig(rig: &MixamoRig) -> Self {
        let mut heads = [Vec3::ZERO; BONE_COUNT];
        let mut display = [Mat3::IDENTITY; BONE_COUNT];
        let mut lengths = [0.01_f32; BONE_COUNT];
        let ground_y = rig.rest[10].y.min(rig.rest[11].y);
        let origin = Vec3::new(
            (rig.rest[7].x + rig.rest[8].x) * 0.5,
            ground_y,
            (rig.rest[7].z + rig.rest[8].z) * 0.5,
        );

        for j in 0..BONE_COUNT {
            heads[j] = rig.rest[j] - origin;
            let dir = rig.bone_direction(j);
            lengths[j] = dir.length().max(0.01);
            display[j] =
                reference_frame(DVec3::new(dir.x as f64, dir.y as f64, dir.z as f64)).as_mat3();
        }

        let mut bones = Vec::with_capacity(BONE_COUNT);
        for j in 0..BONE_COUNT {
            let z_rot = Y_TO_Z * display[j];
            let z_head = Y_TO_Z * heads[j];
            let rows = [
                z_rot.x_axis.x,
                z_rot.y_axis.x,
                z_rot.z_axis.x,
                z_head.x,
                z_rot.x_axis.y,
                z_rot.y_axis.y,
                z_rot.z_axis.y,
                z_head.y,
                z_rot.x_axis.z,
                z_rot.y_axis.z,
                z_rot.z_axis.z,
                z_head.z,
            ];
            bones.push((rig.names[j].clone(), rig.parents[j], rows, lengths[j]));
        }

        let raw_bones_json =
            serde_json::to_string(&bones).expect("valid stream rig bone descriptors");
        let digest = sha256(raw_bones_json.as_bytes());
        let rig_key = hex_encode(&digest);

        Self {
            rig_key,
            rig_key_bytes: digest,
            display,
            bones,
        }
    }

    /// Encodes a live Z-up rigid pose (`BONE_COUNT * 48` little-endian bytes) matching `bone_stream.py::pose`.
    pub fn encode_pose(&self, frame: &PoseFrame) -> Vec<u8> {
        let mut out = Vec::with_capacity(BONE_COUNT * 48);
        for j in 0..BONE_COUNT {
            let rot = Y_TO_Z * frame.world_rotations[j] * self.display[j];
            let pos = Y_TO_Z * frame.world_positions[j];
            let rows = [
                rot.x_axis.x,
                rot.y_axis.x,
                rot.z_axis.x,
                pos.x,
                rot.x_axis.y,
                rot.y_axis.y,
                rot.z_axis.y,
                pos.y,
                rot.x_axis.z,
                rot.y_axis.z,
                rot.z_axis.z,
                pos.z,
            ];
            for v in rows {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn build_rig_packet(
        &self,
        actor_hex: &str,
        actor_name: &str,
        slot: u32,
    ) -> Result<Vec<u8>> {
        let schema = StreamRigSchema {
            version: 2,
            actor: actor_hex,
            name: actor_name,
            slot,
            bones: &self.bones,
            rig_key: &self.rig_key,
            bake: 1,
            selection: 1,
        };
        let json = serde_json::to_vec(&schema)?;
        encode_packet(b'R', &json)
    }
}

const BAKE_QUEUE_WATERMARK: usize = 256 * 1024;

struct BakeCursor {
    actor: String,
    next: usize,
    end: usize,
    base_frame: u32,
}

struct ClientConn {
    stream: TcpStream,
    declared_slots: HashMap<String, (u32, String)>,
    include_selection: bool,
    detached: HashSet<String>,
    rx_buf: Vec<u8>,
    tx_buf: Vec<u8>,
    pending_bake: Option<String>,
    bake: Option<BakeCursor>,
    closed: bool,
}

impl ClientConn {
    fn flush_tx(&mut self) -> bool {
        while !self.tx_buf.is_empty() {
            match self.stream.write(&self.tx_buf) {
                Ok(0) => {
                    self.closed = true;
                    return false;
                }
                Ok(n) => {
                    self.tx_buf.drain(..n);
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                Err(_) => {
                    self.closed = true;
                    return false;
                }
            }
        }
        true
    }

    fn queue_packet(&mut self, pkt: &[u8]) -> bool {
        if self.tx_buf.len() + pkt.len() > 32 * 1024 * 1024 {
            self.closed = true;
            return false;
        }
        self.tx_buf.extend_from_slice(pkt);
        self.flush_tx()
    }
}

/// Non-blocking multi-actor TCP server speaking the full Blender BoneStream protocol.
pub struct BlenderStreamServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    clients: Vec<ClientConn>,
    rig: StreamRig,
    sequence: u64,
    fps: f64,
    recorded_actors: HashMap<String, Vec<(u32, Vec<u8>)>>,
    last_actors: Vec<(u64, String, PoseFrame)>,
}

impl BlenderStreamServer {
    pub fn bind(port: u16, rig: &MixamoRig, _actor_name: &str, fps: f64) -> Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;
        Ok(Self {
            listener,
            local_addr,
            clients: Vec::new(),
            rig: StreamRig::from_rig(rig),
            sequence: 0,
            fps: if fps.is_finite() {
                fps.clamp(1.0, 240.0)
            } else {
                30.0
            },
            recorded_actors: HashMap::new(),
            last_actors: Vec::new(),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Set the rate used to index recorded poses before capture begins.
    pub fn set_capture_fps(&mut self, fps: f64) {
        if self.recorded_actors.is_empty() && fps.is_finite() && fps > 0.0 {
            self.fps = fps.clamp(1.0, 240.0);
        }
    }

    pub fn client_count(&self) -> usize {
        self.clients.len()
    }

    fn accept_sockets_only(&mut self) -> bool {
        let mut added = false;
        while let Ok((stream, _)) = self.listener.accept() {
            let _ = stream.set_nodelay(true);
            let _ = stream.set_nonblocking(true);
            self.clients.push(ClientConn {
                stream,
                declared_slots: HashMap::new(),
                include_selection: false,
                detached: HashSet::new(),
                rx_buf: Vec::new(),
                tx_buf: Vec::new(),
                pending_bake: None,
                bake: None,
                closed: false,
            });
            added = true;
        }
        added
    }

    pub fn accept_new_connections(&mut self) {
        if self.accept_sockets_only() && !self.last_actors.is_empty() {
            let snapshot = self.last_actors.clone();
            self.send_snapshot(&snapshot);
        }
    }

    pub fn broadcast_actors(&mut self, actors: &[(u64, String, PoseFrame)]) {
        let capped = &actors[..actors.len().min(MAX_ACTORS)];
        for (track_id, _, frame) in capped {
            let actor_hex = hex_encode(&actor_id_bytes(*track_id));
            let pose_bytes = self.rig.encode_pose(frame);
            let buf = self.recorded_actors.entry(actor_hex).or_default();
            if buf.len() < MAX_BAKE_FRAMES {
                buf.push((frame.frame_index as u32, pose_bytes));
            }
        }
        self.accept_sockets_only();
        self.poll_client_commands();
        self.last_actors = capped.to_vec();
        self.send_snapshot(capped);
    }

    fn send_snapshot(&mut self, actors: &[(u64, String, PoseFrame)]) {
        if self.clients.is_empty() {
            return;
        }
        let seq = self.sequence;
        self.sequence += 1;

        struct EncodedActor<'a> {
            abytes: [u8; 32],
            ahex: String,
            name: &'a str,
            frame_idx: u32,
            pose_bytes: Vec<u8>,
        }

        let encoded: Vec<EncodedActor<'_>> = actors
            .iter()
            .map(|(tid, name, frame)| {
                let abytes = actor_id_bytes(*tid);
                let ahex = hex_encode(&abytes);
                EncodedActor {
                    abytes,
                    ahex,
                    name: name.as_str(),
                    frame_idx: frame.frame_index as u32,
                    pose_bytes: self.rig.encode_pose(frame),
                }
            })
            .collect();

        let rig = &self.rig;
        self.clients.retain_mut(|c| {
            let active_hexes: HashSet<&str> = encoded.iter().map(|e| e.ahex.as_str()).collect();

            let mut snap = Vec::with_capacity(10 + encoded.len() * (8 + BONE_COUNT * 48) + 64);
            snap.extend_from_slice(&seq.to_le_bytes());

            let visible_entries: Vec<_> = encoded
                .iter()
                .filter(|e| !c.detached.contains(&e.ahex))
                .take(MAX_ACTORS)
                .collect();
            let visible_hexes: HashSet<&str> =
                visible_entries.iter().map(|e| e.ahex.as_str()).collect();

            let mut actor_slots = Vec::with_capacity(visible_entries.len());
            for entry in &visible_entries {
                let ahex = &entry.ahex;
                let aname = entry.name;
                let slot = if let Some(&(existing_slot, ref prev_key)) = c.declared_slots.get(ahex)
                {
                    if prev_key != &rig.rig_key {
                        let Ok(rpkt) = rig.build_rig_packet(ahex, aname, existing_slot) else {
                            return false;
                        };
                        if !c.queue_packet(&rpkt) {
                            return false;
                        }
                        c.declared_slots
                            .insert(ahex.clone(), (existing_slot, rig.rig_key.clone()));
                    }
                    existing_slot
                } else {
                    let occupied: HashSet<u32> = c.declared_slots.values().map(|v| v.0).collect();
                    let next_slot = (1..=MAX_ACTORS as u32)
                        .find(|s| !occupied.contains(s))
                        .or_else(|| {
                            let evict_key = c
                                .declared_slots
                                .keys()
                                .find(|k| !active_hexes.contains(k.as_str()))
                                .or_else(|| {
                                    c.declared_slots
                                        .keys()
                                        .find(|k| !visible_hexes.contains(k.as_str()))
                                })?
                                .clone();
                            c.declared_slots.remove(&evict_key).map(|(s, _)| s)
                        });
                    let Some(next_slot) = next_slot else {
                        continue;
                    };
                    let Ok(rpkt) = rig.build_rig_packet(ahex, aname, next_slot) else {
                        return false;
                    };
                    if !c.queue_packet(&rpkt) {
                        return false;
                    }
                    c.declared_slots
                        .insert(ahex.clone(), (next_slot, rig.rig_key.clone()));
                    next_slot
                };
                actor_slots.push((slot, *entry));
            }

            snap.extend_from_slice(&(actor_slots.len() as u16).to_le_bytes());
            for (slot, entry) in &actor_slots {
                snap.extend_from_slice(&slot.to_le_bytes());
                snap.extend_from_slice(&entry.frame_idx.to_le_bytes());
                snap.extend_from_slice(&entry.pose_bytes);
            }

            if c.include_selection {
                snap.extend_from_slice(&(actor_slots.len() as u16).to_le_bytes());
                for (_, entry) in &actor_slots {
                    snap.extend_from_slice(&entry.abytes);
                }
            }

            let Ok(spkt) = encode_packet(b'S', &snap) else {
                return false;
            };
            if c.tx_buf.len() > 256 * 1024 {
                c.flush_tx()
            } else {
                c.queue_packet(&spkt)
            }
        });
    }

    pub fn poll_client_commands(&mut self) {
        for client in &mut self.clients {
            if !client.flush_tx() {
                continue;
            }
            let mut tmp = [0u8; 4096];
            loop {
                match client.stream.read(&mut tmp) {
                    Ok(0) => {
                        client.closed = true;
                        break;
                    }
                    Ok(n) => client.rx_buf.extend_from_slice(&tmp[..n]),
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => {
                        client.closed = true;
                        break;
                    }
                }
            }
            if client.closed {
                continue;
            }
            while !client.rx_buf.is_empty() {
                let tag = client.rx_buf[0];
                match tag {
                    b'V' => {
                        client.include_selection = true;
                        client.rx_buf.drain(..1);
                    }
                    b'A' => {
                        if client.rx_buf.len() < 33 {
                            break;
                        }
                        let actor = hex_encode(&client.rx_buf[1..33]);
                        client.detached.insert(actor);
                        client.rx_buf.drain(..33);
                    }
                    b'B' => {
                        if client.rx_buf.len() < 65 {
                            break;
                        }
                        client.include_selection = true;
                        let req_actor = hex_encode(&client.rx_buf[1..33]);
                        let req_key = hex_encode(&client.rx_buf[33..65]);
                        client.rx_buf.drain(..65);
                        if req_key == self.rig.rig_key
                            && self.recorded_actors.contains_key(&req_actor)
                        {
                            if client.pending_bake.is_none() && client.bake.is_none() {
                                client.pending_bake = Some(req_actor);
                            }
                        } else if let Ok(err_pkt) =
                            encode_packet(b'F', b"Unexpected actor or rig key for bake.")
                        {
                            client.queue_packet(&err_pkt);
                        }
                    }
                    _ => {
                        client.rx_buf.drain(..1);
                    }
                }
            }
        }
        self.clients.retain(|c| !c.closed);

        for idx in 0..self.clients.len() {
            if let Some(actor) = self.clients[idx].pending_bake.take() {
                if self.begin_bake(idx, &actor).is_err() {
                    self.clients[idx].closed = true;
                }
            }
            if !self.clients[idx].closed && self.pump_bake(idx).is_err() {
                self.clients[idx].closed = true;
            }
        }
        self.clients.retain(|c| !c.closed);
    }

    fn begin_bake(&mut self, idx: usize, actor_hex: &str) -> Result<()> {
        let Some(poses) = self.recorded_actors.get(actor_hex) else {
            let err = encode_packet(b'F', b"No recorded frames available to bake.")?;
            self.clients[idx].queue_packet(&err);
            return Ok(());
        };
        if poses.is_empty() {
            let err = encode_packet(b'F', b"No recorded frames available to bake.")?;
            self.clients[idx].queue_packet(&err);
            return Ok(());
        }
        let base_frame = poses[0].0;
        let count = poses
            .last()
            .map_or(0, |(idx, _)| idx.saturating_sub(base_frame) as usize + 1);
        if count > MAX_BAKE_FRAMES {
            let err = encode_packet(b'F', b"Recorded motion exceeds 36,000-frame bake limit.")?;
            self.clients[idx].queue_packet(&err);
            return Ok(());
        }
        let header = BakeHeader {
            actor: actor_hex,
            rig: &self.rig.rig_key,
            fps: self.fps,
            frames: count,
        };
        let hdr_pkt = encode_packet(b'H', &serde_json::to_vec(&header)?)?;
        if !self.clients[idx].queue_packet(&hdr_pkt) {
            anyhow::bail!("peer closed connection");
        }

        self.clients[idx].bake = Some(BakeCursor {
            actor: actor_hex.to_owned(),
            next: 0,
            end: poses.len(),
            base_frame,
        });
        Ok(())
    }

    fn pump_bake(&mut self, idx: usize) -> Result<()> {
        let client = &mut self.clients[idx];
        let Some(mut cursor) = client.bake.take() else {
            return Ok(());
        };
        let poses = &self.recorded_actors[&cursor.actor];
        // Bound work per poll even on fast peers and never queue an entire take.
        for _ in 0..4 {
            if client.tx_buf.len() >= BAKE_QUEUE_WATERMARK {
                break;
            }
            if cursor.next == cursor.end {
                anyhow::ensure!(
                    client.queue_packet(&encode_packet(b'Z', &[1])?),
                    "peer closed connection"
                );
                return Ok(());
            }
            let end = (cursor.next + 16).min(cursor.end);
            let mut payload = Vec::with_capacity((end - cursor.next) * (4 + BONE_COUNT * 48));
            for (frame_idx, pose) in &poses[cursor.next..end] {
                payload
                    .extend_from_slice(&frame_idx.saturating_sub(cursor.base_frame).to_le_bytes());
                payload.extend_from_slice(pose);
            }
            anyhow::ensure!(
                client.queue_packet(&encode_packet(b'D', &payload)?),
                "peer closed connection"
            );
            cursor.next = end;
        }
        client.bake = Some(cursor);
        Ok(())
    }
}

pub fn encode_packet(tag: u8, payload: &[u8]) -> Result<Vec<u8>> {
    let size = 1 + payload.len();
    anyhow::ensure!(
        size <= MAX_PACKET_SIZE,
        "Bone stream packet exceeds 1 MiB limit"
    );
    let mut out = Vec::with_capacity(4 + size);
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.push(tag);
    out.extend_from_slice(payload);
    Ok(out)
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

/// Streaming pure-Rust SHA-256 matching `hashlib.sha256` (zero extra crate dependency).
pub(crate) struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub(crate) fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = self.state;
        for (i, &k) in Self::K.iter().enumerate() {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (hv, add) in self.state.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(add);
        }
    }

    pub(crate) fn update(&mut self, mut input: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(input.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(input.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&input[..take]);
            self.buf_len += take;
            input = &input[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        let (chunks, rest) = input.as_chunks::<64>();
        for chunk in chunks {
            self.compress(chunk);
        }
        if !rest.is_empty() {
            self.buf[..rest.len()].copy_from_slice(rest);
            self.buf_len = rest.len();
        }
    }

    pub(crate) fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.saturating_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, &v) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
        }
        out
    }
}

fn sha256(input: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(input);
    h.finalize()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn read_packet(s: &mut TcpStream) -> (u8, Vec<u8>) {
        let mut hdr = [0u8; 4];
        s.read_exact(&mut hdr).unwrap();
        let len = u32::from_le_bytes(hdr) as usize;
        let mut body = vec![0u8; len];
        s.read_exact(&mut body).unwrap();
        (body[0], body[1..].to_vec())
    }

    #[test]
    fn bake_sends_bounded_batches_and_freezes_the_requested_range() {
        const FRAMES: u32 = 129;
        let rig = MixamoRig::default();
        let mut server = BlenderStreamServer::bind(0, &rig, "Actor", 30.0).unwrap();
        server.set_capture_fps(59.94);
        let mut peer = TcpStream::connect(server.local_addr()).unwrap();
        peer.set_read_timeout(Some(std::time::Duration::from_secs(3)))
            .unwrap();
        server.accept_new_connections();
        let actor = hex_encode(&actor_id_bytes(1));
        let pose = server
            .rig
            .encode_pose(&PoseFrame::neutral(&rig, 0, 0.0, rig.rest[0]));
        let first_frame = 8;
        server.recorded_actors.insert(
            actor.clone(),
            (first_frame..first_frame + FRAMES)
                .map(|i| (i, pose.clone()))
                .collect(),
        );
        server.begin_bake(0, &actor).unwrap();
        server.pump_bake(0).unwrap();
        let cursor = server.clients[0].bake.as_ref().unwrap();
        assert!((1..=64).contains(&cursor.next));
        server
            .recorded_actors
            .get_mut(&actor)
            .unwrap()
            .push((first_frame + FRAMES, pose));
        let reader = std::thread::spawn(move || {
            let (tag, payload) = read_packet(&mut peer);
            assert_eq!(tag, b'H');
            let header: serde_json::Value = serde_json::from_slice(&payload).unwrap();
            assert_eq!(header["fps"].as_f64(), Some(59.94));
            assert_eq!(header["frames"].as_u64(), Some(u64::from(FRAMES)));
            let mut frames = 0;
            loop {
                let (tag, payload) = read_packet(&mut peer);
                match tag {
                    b'D' => {
                        for frame in payload.as_chunks::<{ 4 + BONE_COUNT * 48 }>().0 {
                            assert_eq!(u32::from_le_bytes(frame[..4].try_into().unwrap()), frames);
                            frames += 1;
                        }
                    }
                    b'Z' => break,
                    _ => panic!("unexpected bake tag: {tag}"),
                }
            }
            assert_eq!(frames, FRAMES);
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !reader.is_finished() && std::time::Instant::now() < deadline {
            server.poll_client_commands();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        reader.join().unwrap();
    }

    #[test]
    fn test_sha256_and_multi_actor_stream_bake_roundtrip() {
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let rig = MixamoRig::default();
        let mut server = BlenderStreamServer::bind(0, &rig, "Actor 1", 30.0).unwrap();
        let addr = server.local_addr();
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();

        let f1 = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));
        let f2 = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.8, 0.94, 0.0));
        server.broadcast_actors(&[
            (1, "Actor 1".to_string(), f1),
            (2, "Actor 2".to_string(), f2),
        ]);

        let (tag_r1, _) = read_packet(&mut client);
        let (tag_r2, _) = read_packet(&mut client);
        assert_eq!((tag_r1, tag_r2), (b'R', b'R'));

        let (tag_s, payload_s) = read_packet(&mut client);
        assert_eq!(tag_s, b'S');
        assert_eq!(payload_s.len(), 10 + 2 * (8 + BONE_COUNT * 48));

        // Request bake for actor 2
        let mut req = Vec::with_capacity(65);
        req.push(b'B');
        req.extend_from_slice(&actor_id_bytes(2));
        req.extend_from_slice(&server.rig.rig_key_bytes);
        client.write_all(&req).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(15));
        server.poll_client_commands();

        let (t1, _) = read_packet(&mut client);
        let (t2, _) = read_packet(&mut client);
        let (t3, z) = read_packet(&mut client);
        assert_eq!((t1, t2, t3), (b'H', b'D', b'Z'));
        assert_eq!(z, vec![1]);
    }
}
