//! Local TCP BoneStream server matching `ref/mocap/bone_stream.py` and `rgbmocap_bone_stream.py`.
//!
//! Protocol packet framing: `<u32 length><u8 tag><payload>` where `length = 1 + payload.len()`.
//! Server tags: `'R'` (JSON rig schema), `'S'` (live pose snapshot), `'H'` (bake header),
//! `'D'` (bake frame batch), `'Z'` (bake done), `'F'` (bake error).
//! Client tags: `'V'` (enable selection tracking), `'B'` (request bake), `'A'` (detach actor).

use anyhow::Result;
use glam::{DMat3, DVec3, Mat3, Vec3};
use serde::Serialize;
use std::collections::HashSet;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};

use crate::skeleton::{reference_frame, MixamoRig, PoseFrame, BONE_COUNT, Y_TO_Z};

pub const BLENDER_STREAM_PORT: u16 = 49168;
pub const MAX_PACKET_SIZE: usize = 1024 * 1024;
pub const MAX_BAKE_FRAMES: usize = 36_000;

/// 32-byte actor UUID hex (16 bytes zero-padded or deterministic actor hex, matching 64 hex chars / 32 raw bytes in Blender add-on).
pub const DEFAULT_ACTOR_ID_BYTES: [u8; 32] = *b"KINARA_ACTOR_01_0000000000000001";

#[derive(Debug, Clone, Serialize)]
struct StreamRigSchema<'a> {
    version: u32,
    actor: &'a str,
    name: &'a str,
    slot: u32,
    bones: &'a [(String, i32, [f32; 12], f32)],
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
    pub actor_bytes: [u8; 32],
    pub actor_hex: String,
    pub actor_name: String,
    pub rig_key: String,
    pub rig_key_bytes: [u8; 32],
    pub display: [Mat3; BONE_COUNT],
    bones: Vec<(String, i32, [f32; 12], f32)>,
}

impl StreamRig {
    pub fn from_rig(rig: &MixamoRig, actor_name: &str) -> Self {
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
            display[j] = reference_frame(DVec3::new(dir.x as f64, dir.y as f64, dir.z as f64))
                .as_mat3();
        }

        let mut bones = Vec::with_capacity(BONE_COUNT);
        for j in 0..BONE_COUNT {
            let z_rot = Y_TO_Z * display[j];
            let z_head = Y_TO_Z * heads[j];
            // Row-major 3x4 matrix [R | t] matching `(Y_TO_Z @ np.c_[bind, heads]).ravel()`
            let rows = [
                z_rot.x_axis.x, z_rot.y_axis.x, z_rot.z_axis.x, z_head.x,
                z_rot.x_axis.y, z_rot.y_axis.y, z_rot.z_axis.y, z_head.y,
                z_rot.x_axis.z, z_rot.y_axis.z, z_rot.z_axis.z, z_head.z,
            ];
            bones.push((rig.names[j].clone(), rig.parents[j], rows, lengths[j]));
        }

        let raw_bones_json =
            serde_json::to_string(&bones).expect("valid stream rig bone descriptors");
        let digest = sha256(raw_bones_json.as_bytes());
        let rig_key = hex_encode(&digest);
        let actor_hex = hex_encode(&DEFAULT_ACTOR_ID_BYTES);

        Self {
            actor_bytes: DEFAULT_ACTOR_ID_BYTES,
            actor_hex,
            actor_name: actor_name.to_string(),
            rig_key,
            rig_key_bytes: digest,
            display,
            bones,
        }
    }

    /// Encodes a live Z-up rigid pose (`52 * 48` little-endian bytes) matching `bone_stream.py::pose`.
    pub fn encode_pose(&self, frame: &PoseFrame) -> Vec<u8> {
        let mut out = Vec::with_capacity(BONE_COUNT * 48);
        let base_shift = Vec3::ZERO;
        let _ = (DMat3::IDENTITY, base_shift);
        for j in 0..BONE_COUNT {
            let rot = Y_TO_Z * frame.world_rotations[j] * self.display[j];
            let pos = Y_TO_Z * frame.world_positions[j];
            let rows = [
                rot.x_axis.x, rot.y_axis.x, rot.z_axis.x, pos.x,
                rot.x_axis.y, rot.y_axis.y, rot.z_axis.y, pos.y,
                rot.x_axis.z, rot.y_axis.z, rot.z_axis.z, pos.z,
            ];
            for v in rows {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    pub fn build_rig_packet(&self, slot: u32) -> Result<Vec<u8>> {
        let schema = StreamRigSchema {
            version: 2,
            actor: &self.actor_hex,
            name: &self.actor_name,
            slot,
            bones: &self.bones,
            bake: 1,
            selection: 1,
        };
        let json = serde_json::to_vec(&schema)?;
        encode_packet(b'R', &json)
    }
}

struct ClientConn {
    stream: TcpStream,
    declared_key: Option<String>,
    include_selection: bool,
    detached: HashSet<String>,
    rx_buf: Vec<u8>,
}

/// Non-blocking TCP server speaking the full Blender BoneStream protocol (`'R'/'S'/'V'/'B'/'A'/'H'/'D'/'Z'/'F'`).
pub struct BlenderStreamServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    clients: Vec<ClientConn>,
    rig: StreamRig,
    sequence: u64,
    fps: f64,
    recorded_poses: Vec<Vec<u8>>,
    last_frame: Option<PoseFrame>,
}

impl BlenderStreamServer {
    pub fn bind(port: u16, rig: &MixamoRig, actor_name: &str, fps: f64) -> Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;
        Ok(Self {
            listener,
            local_addr,
            clients: Vec::new(),
            rig: StreamRig::from_rig(rig, actor_name),
            sequence: 0,
            fps: fps.clamp(1.0, 240.0),
            recorded_poses: Vec::new(),
            last_frame: None,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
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
                declared_key: None,
                include_selection: false,
                detached: HashSet::new(),
                rx_buf: Vec::new(),
            });
            added = true;
        }
        added
    }

    pub fn accept_new_connections(&mut self) {
        if self.accept_sockets_only() {
            if let Some(last) = self.last_frame.clone() {
                self.send_snapshot(&last);
            }
        }
    }

    pub fn broadcast_frame(&mut self, frame: &PoseFrame) {
        let pose_bytes = self.rig.encode_pose(frame);
        if self.recorded_poses.len() < MAX_BAKE_FRAMES {
            self.recorded_poses.push(pose_bytes);
        }
        self.accept_sockets_only();
        self.poll_client_commands();
        self.last_frame = Some(frame.clone());
        self.send_snapshot(frame);
    }

    fn send_snapshot(&mut self, frame: &PoseFrame) {
        if self.clients.is_empty() {
            return;
        }

        let pose_bytes = self.rig.encode_pose(frame);
        let slot = 1u32;
        let frame_idx = frame.frame_index as u32;
        let seq = self.sequence;
        self.sequence += 1;

        let rig_packet = match self.rig.build_rig_packet(slot) {
            Ok(p) => p,
            Err(_) => return,
        };

        let mut base_snapshot = Vec::with_capacity(10 + 8 + pose_bytes.len());
        base_snapshot.extend_from_slice(&seq.to_le_bytes());
        base_snapshot.extend_from_slice(&1u16.to_le_bytes());
        base_snapshot.extend_from_slice(&slot.to_le_bytes());
        base_snapshot.extend_from_slice(&frame_idx.to_le_bytes());
        base_snapshot.extend_from_slice(&pose_bytes);

        let mut sel_snapshot = base_snapshot.clone();
        sel_snapshot.extend_from_slice(&1u16.to_le_bytes());
        sel_snapshot.extend_from_slice(&self.rig.actor_bytes);

        let pkt_plain = match encode_packet(b'S', &base_snapshot) {
            Ok(p) => p,
            Err(_) => return,
        };
        let pkt_sel = match encode_packet(b'S', &sel_snapshot) {
            Ok(p) => p,
            Err(_) => return,
        };

        self.clients.retain_mut(|c| {
            if c.detached.contains(&self.rig.actor_hex) {
                return true;
            }
            if c.declared_key.as_deref() != Some(&self.rig.rig_key) {
                if write_all_nonblocking(&mut c.stream, &rig_packet).is_err() {
                    return false;
                }
                c.declared_key = Some(self.rig.rig_key.clone());
            }
            let pkt = if c.include_selection { &pkt_sel } else { &pkt_plain };
            write_all_nonblocking(&mut c.stream, pkt).is_ok()
        });
    }

    pub fn poll_client_commands(&mut self) {
        let mut to_bake: Vec<usize> = Vec::new();
        for idx in 0..self.clients.len() {
            let mut tmp = [0u8; 4096];
            let mut closed = false;
            loop {
                match self.clients[idx].stream.read(&mut tmp) {
                    Ok(0) => {
                        closed = true;
                        break;
                    }
                    Ok(n) => self.clients[idx].rx_buf.extend_from_slice(&tmp[..n]),
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(_) => {
                        closed = true;
                        break;
                    }
                }
            }
            if closed {
                self.clients[idx].rx_buf.clear();
                self.clients[idx].declared_key = Some("__CLOSED__".to_string());
                continue;
            }
            while !self.clients[idx].rx_buf.is_empty() {
                let tag = self.clients[idx].rx_buf[0];
                match tag {
                    b'V' => {
                        self.clients[idx].include_selection = true;
                        self.clients[idx].rx_buf.drain(..1);
                    }
                    b'A' => {
                        if self.clients[idx].rx_buf.len() < 33 {
                            break;
                        }
                        let actor = hex_encode(&self.clients[idx].rx_buf[1..33]);
                        self.clients[idx].detached.insert(actor);
                        self.clients[idx].rx_buf.drain(..33);
                    }
                    b'B' => {
                        if self.clients[idx].rx_buf.len() < 65 {
                            break;
                        }
                        self.clients[idx].include_selection = true;
                        let req_actor = hex_encode(&self.clients[idx].rx_buf[1..33]);
                        let req_key = hex_encode(&self.clients[idx].rx_buf[33..65]);
                        self.clients[idx].rx_buf.drain(..65);
                        if req_actor == self.rig.actor_hex && req_key == self.rig.rig_key {
                            to_bake.push(idx);
                        } else if let Ok(err_pkt) = encode_packet(b'F', b"Unexpected actor or rig key for bake.") {
                            let _ = write_all_nonblocking(&mut self.clients[idx].stream, &err_pkt);
                        }
                    }
                    _ => {
                        self.clients[idx].rx_buf.drain(..1);
                    }
                }
            }
        }
        self.clients.retain(|c| c.declared_key.as_deref() != Some("__CLOSED__"));

        for idx in to_bake {
            if idx < self.clients.len() {
                let _ = self.send_bake_to_client(idx);
            }
        }
    }

    fn send_bake_to_client(&mut self, idx: usize) -> Result<()> {
        if self.recorded_poses.is_empty() {
            let err = encode_packet(b'F', b"No recorded frames available to bake.")?;
            let _ = write_all_nonblocking(&mut self.clients[idx].stream, &err);
            return Ok(());
        }
        let header = BakeHeader {
            actor: &self.rig.actor_hex,
            rig: &self.rig.rig_key,
            fps: self.fps,
            frames: self.recorded_poses.len(),
        };
        let hdr_pkt = encode_packet(b'H', &serde_json::to_vec(&header)?)?;
        write_all_nonblocking(&mut self.clients[idx].stream, &hdr_pkt)?;

        // Batch frames in chunks of 16 matching `ref/mocap/bone_stream.py:105`
        for chunk in self.recorded_poses.chunks(16) {
            let mut payload = Vec::with_capacity(chunk.len() * (4 + BONE_COUNT * 48));
            let base = (chunk.as_ptr() as usize - self.recorded_poses.as_ptr() as usize)
                / std::mem::size_of::<Vec<u8>>();
            for (k, pose) in chunk.iter().enumerate() {
                payload.extend_from_slice(&((base + k) as u32).to_le_bytes());
                payload.extend_from_slice(pose);
            }
            let pkt = encode_packet(b'D', &payload)?;
            write_all_nonblocking(&mut self.clients[idx].stream, &pkt)?;
        }
        let done_pkt = encode_packet(b'Z', &[1u8])?;
        write_all_nonblocking(&mut self.clients[idx].stream, &done_pkt)?;
        Ok(())
    }
}

pub fn encode_packet(tag: u8, payload: &[u8]) -> Result<Vec<u8>> {
    let size = 1 + payload.len();
    anyhow::ensure!(size <= MAX_PACKET_SIZE, "Bone stream packet exceeds 1 MiB limit");
    let mut out = Vec::with_capacity(4 + size);
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.push(tag);
    out.extend_from_slice(payload);
    Ok(out)
}

fn write_all_nonblocking(stream: &mut TcpStream, mut data: &[u8]) -> std::io::Result<()> {
    let mut retries = 0usize;
    while !data.is_empty() {
        match stream.write(data) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    ErrorKind::WriteZero,
                    "peer closed connection",
                ))
            }
            Ok(n) => {
                data = &data[n..];
                retries = 0;
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock && retries < 200 => {
                retries += 1;
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

/// Pure-Rust SHA-256 matching `hashlib.sha256` (zero extra crate dependency).
fn sha256(input: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = input.to_vec();
    let bit_len = (input.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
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
        for (hv, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(add);
        }
    }
    let mut out = [0u8; 32];
    for (i, &v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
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
    fn test_sha256_vector_and_stream_bake_roundtrip() {
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let rig = MixamoRig::default();
        let mut server = BlenderStreamServer::bind(0, &rig, "Actor 1", 30.0).unwrap();
        let addr = server.local_addr();
        let mut client = TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(std::time::Duration::from_secs(2))).unwrap();

        let frame = PoseFrame::neutral(&rig, 0, 0.0, Vec3::new(0.0, 0.94, 0.0));
        server.broadcast_frame(&frame);

        let (tag_r, payload_r) = read_packet(&mut client);
        assert_eq!(tag_r, b'R');
        let schema: serde_json::Value = serde_json::from_slice(&payload_r).unwrap();
        assert_eq!(schema["bones"].as_array().unwrap().len(), 52);
        assert_eq!(schema["bake"], 1);
        assert_eq!(schema["selection"], 1);

        let (tag_s, payload_s) = read_packet(&mut client);
        assert_eq!(tag_s, b'S');
        assert_eq!(payload_s.len(), 10 + 8 + 52 * 48);

        // Request bake ('B' + actor[32] + rig_key[32])
        let mut req = Vec::with_capacity(65);
        req.push(b'B');
        req.extend_from_slice(&server.rig.actor_bytes);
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
