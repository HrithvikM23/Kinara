"""TCP receiver and stream management for Kinara live capture."""
import json
import socket
import struct
import time
import traceback

import bpy # type: ignore

from .bake import BakeJob
from .constants import (
    ACTOR, ACTOR_FRAME, ACTOR_ID_BYTES, LIMIT, MAX_ACTORS, MAX_BAD_FRAMES, MAX_BONES, OWNER,
    PoseError, RECOVERABLE, SELECTION_COUNT, SKELETON, SNAPSHOT,
)
from .rig import canonical_rigs, RigTarget, valid_actor_id


class Receiver:
    def __init__(self):
        self.sock = None
        self.data = bytearray()
        self.tx_buf = bytearray()
        self.schemas = {}
        self.rigs = {}
        self.recorded_rigs = {}
        self.sequence = -1
        self.snapshot = None
        self.view_layer = None
        self.visible = None
        self.selected = None
        self.bake = None
        self.bake_pending = False
        self.bake_status = ''
        self.detached = set()
        self.scene_id = self.target_layer = None
        self.generation = 0
        self.selection_requested = False
        self.paused_for_context = False
        self.bad_frames = 0
        self.status = 'Disconnected'

    def connect(self, port, context=None):
        self.close()
        sock = socket.create_connection(('127.0.0.1', port), timeout=2.0)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setblocking(False)
        except OSError:
            sock.close()
            raise
        self.sock = sock
        if context is not None:
            self.scene_id, self.target_layer = context.scene.session_uid, context.view_layer.name
            self.view_layer = context.view_layer
        self.status = 'Connected - waiting for people'

    def close(self, status='Disconnected'):
        self.generation += 1
        if self.bake is not None:
            self.stop_bake('Bake stopped because the stream disconnected.')
        self.bake_pending = False
        self.detached.clear()
        if self.sock is not None:
            self.sock.close()
        self.sock = None
        self.data.clear()
        self.tx_buf.clear()
        self.schemas.clear()
        self.rigs.clear()
        self.recorded_rigs.clear()
        self.sequence = -1
        self.snapshot = None
        self.view_layer = None
        self.visible = None
        self.selected = None
        self.scene_id = self.target_layer = None
        self.selection_requested = False
        self.paused_for_context = False
        self.bad_frames = 0
        self.status = status

    def _flush_tx(self):
        while self.tx_buf and self.sock is not None:
            try:
                sent = self.sock.send(self.tx_buf)
            except BlockingIOError:
                break
            if sent == 0:
                raise ConnectionResetError('Stream socket closed.')
            del self.tx_buf[:sent]

    def _send(self, data):
        self.tx_buf.extend(data)
        self._flush_tx()

    def in_target(self, context):
        return self.scene_id == context.scene.session_uid and self.target_layer == context.view_layer.name

    def bake_target(self, context):
        if (self.sock is None or self.bake_pending or self.bake is not None
                or context.mode != 'OBJECT' or not self.in_target(context)
                or self.view_layer != context.view_layer):
            return None
        def bakeable(pair):
            try:
                obj = pair[0].object
                return obj.get(OWNER) and context.view_layer.objects.get(obj.name) == obj
            except ReferenceError:  # The user deleted this generated rig.
                return False

        targets = [pair for pair in self.recorded_rigs.values() if bakeable(pair)]
        selected = next((pair for pair in targets if pair[0].object == context.active_object), None)
        if selected is not None:
            return selected
        live = [pair for pair in targets if pair[0] in self.rigs.values()]
        candidates = live or targets
        return candidates[0] if len(candidates) == 1 else None

    def request_bake(self, context):
        target = self.bake_target(context)
        if target is None:
            raise ValueError('Select a recorded Kinara armature in Object Mode.')
        job = BakeJob(context, *target)
        assert self.sock is not None
        self._send(b'B' + bytes.fromhex(job.actor) + bytes.fromhex(job.key))
        self.bake = job
        self.bake_pending = True
        self.bake_status = 'Requesting recorded motion...'

    def stop_bake(self, message):
        if self.bake is not None:
            self.bake.cancel()
        self.bake = None
        self.bake_status = message

    def bake_packet(self, kind, payload):
        job = self.bake
        if kind in (ord('F'), ord('Z')):
            self.bake_pending = False
        if job is None:
            return
        job.last_progress = time.monotonic()
        try:
            if kind == ord('H'):
                job.start(payload)
            elif kind == ord('D'):
                job.receive(payload)
                self.bake_status = f'Receiving motion - {len(job.times)} frames'
            elif kind == ord('Z'):
                job.prepare_action()
                self.bake_status = 'Writing Blender keyframes...'
            else:
                self.stop_bake(payload.decode('utf-8', errors='replace'))
        except RECOVERABLE as error:
            self.stop_bake(str(error))

    def advance_bake(self, context):
        job = self.bake
        if job is None:
            return False
        try:
            job.check_context(context)
            if job.curves is None:
                if time.monotonic() - job.last_progress > 15:
                    self.stop_bake('Kinara stopped sending bake frames. Reconnect to retry.')
                    return True
                return False
            if not job.write_curves(time.perf_counter() + .008):
                return True
            job.commit()
        except RECOVERABLE as error:
            self.stop_bake(str(error))
            return True
        self.detached.add(job.actor)
        self.recorded_rigs.pop(job.actor, None)
        self.rigs = {slot: rig for slot, rig in self.rigs.items() if self.schemas[slot]['actor'] != job.actor}
        if self.visible is not None:
            self.visible.discard(job.rig.object)
        self.bake = None
        self.bake_status = f'Baked {len(job.times)} frames - rig detached'
        if self.sock is not None:
            try:
                self._send(b'A' + bytes.fromhex(job.actor))
            except OSError:
                self.close('Stream stopped after baking.')
        return True

    def apply(self, context, payload):
        sequence, count = SNAPSHOT.unpack_from(payload)
        if sequence <= self.sequence:
            return False
        if count > MAX_ACTORS:
            raise ValueError('Too many people in stream.')
        offset = SNAPSHOT.size
        entries = {}
        for _ in range(count):
            slot, _frame = ACTOR_FRAME.unpack_from(payload, offset)
            schema = self.schemas[slot]
            offset += ACTOR_FRAME.size
            end = offset + len(schema['bones']) * 48
            if slot in entries or end > len(payload):
                raise ValueError('Invalid pose size or slot.')
            entries[slot] = offset
            offset = end

        selected = None
        if offset < len(payload):
            total, = SELECTION_COUNT.unpack_from(payload, offset)
            offset += SELECTION_COUNT.size
            if total > MAX_ACTORS or len(payload) != offset + total * ACTOR_ID_BYTES:
                raise ValueError('Invalid stream selection.')
            selected = {payload[start:start + ACTOR_ID_BYTES].hex()
                        for start in range(offset, len(payload), ACTOR_ID_BYTES)}

        if selected is not None:
            self.detached.intersection_update(selected)

        visible = set()
        live = {}
        bad = False
        for slot, offset in entries.items():
            if self.schemas[slot]['actor'] in self.detached:
                continue
            rig = self.rigs.get(slot)
            if rig is None:
                rig = RigTarget(context, self.schemas[slot])
            try:
                rig.apply(payload, offset)
            except PoseError:
                bad = True
            live[slot] = rig
            schema = self.schemas[slot]
            if schema.get('bake') == 1:
                self.recorded_rigs[schema['actor']] = (rig, schema)
            visible.add(rig.object)
        self.bad_frames = self.bad_frames + 1 if bad else 0
        if self.bad_frames > MAX_BAD_FRAMES:
            raise ValueError('Too many invalid pose frames in a row.')

        self.rigs = live
        if self.visible != visible:
            for obj in canonical_rigs(context.scene):
                if context.view_layer.objects.get(obj.name) == obj and obj.hide_get() == (obj in visible):
                    obj.hide_set(obj not in visible)
            self.visible = visible
        self.sequence = sequence
        self.selected = selected
        self.status = f'Connected - {count} people' if count else 'Connected - waiting for people'
        if bad:
            self.status += ' - skipping invalid pose'
        return True

    def tick(self, context):
        if self.sock is None:
            return False
        try:
            if self.scene_id is None:
                self.scene_id, self.target_layer = context.scene.session_uid, context.view_layer.name
            redraw = self.advance_bake(context)
            if self.sock is None:
                return True
            self._flush_tx()
            try:
                if len(self.data) < LIMIT + 4:
                    chunk = self.sock.recv(256 * 1024)
                    if not chunk:
                        self.close('Stream stopped in Kinara')
                        return True
                    self.data.extend(chunk)
            except BlockingIOError:
                pass
            stop = time.perf_counter() + .004
            while len(self.data) >= 5 and time.perf_counter() < stop:
                size, = struct.unpack_from('<I', self.data)
                if not 2 <= size <= LIMIT:
                    raise ValueError('Invalid stream message size.')
                if len(self.data) < size + 4:
                    break
                kind = self.data[4]
                payload = bytes(self.data[5:size + 4])
                del self.data[:size + 4]
                if kind == ord('R'):
                    schema = json.loads(payload)
                    slot = schema['slot']
                    if (schema['version'] != 2 or type(slot) is not int or not 1 <= slot <= MAX_ACTORS
                            or not valid_actor_id(schema['actor'])
                            or not isinstance(schema['name'], str) or not 1 <= len(schema['bones']) <= MAX_BONES):
                        raise ValueError('Invalid stream rig declaration.')
                    schema['actor'] = schema['actor'].lower()
                    self.schemas[slot] = schema
                    self.rigs.pop(slot, None)
                    self.snapshot = None
                    if schema.get('selection') == 1 and not self.selection_requested:
                        self._send(b'V')
                        self.selection_requested = True
                elif kind == ord('S'):
                    self.snapshot = payload
                elif kind in (ord('H'), ord('D'), ord('Z'), ord('F')):
                    self.bake_packet(kind, payload)
                    redraw = True
                else:
                    raise ValueError('Unexpected stream message.')
            if not self.in_target(context):
                if not self.paused_for_context:
                    self.paused_for_context = True
                    self.status = 'Paused - return to the connected scene and view layer'
                    return True
                return redraw
            if self.paused_for_context:
                self.paused_for_context = False
                self.sequence = -1
            if context.mode != 'OBJECT':
                self.rigs.clear()
                self.sequence = -1
                return redraw
            if context.view_layer != self.view_layer:
                self.view_layer = context.view_layer
                self.rigs.clear()
                self.sequence = -1
                self.visible = None
            return (self.snapshot is not None and self.apply(context, self.snapshot)) or redraw
        except RECOVERABLE as error:
            traceback.print_exc()
            self.close(str(error))
            return True


receiver = Receiver()


def tick():
    if receiver.tick(bpy.context) and bpy.context.screen:
        for area in bpy.context.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
    return 0.02 if receiver.sock is not None else None


def stop_timer():
    if bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)


def inactive_rigs(context):
    if receiver.sock is not None:
        if (not receiver.in_target(context)
                or (receiver.selected is None and not any(s.get('selection') == 1 for s in receiver.schemas.values()) and receiver.visible is None)):
            return None
        if receiver.selected is not None:
            active_ids = set(receiver.selected) - set(receiver.detached)
            candidates = {obj for obj in canonical_rigs(context.scene)
                          if obj[ACTOR].lower() not in active_ids and obj.library is None and len(obj.users_scene) == 1}
        else:
            visible = receiver.visible or ()
            candidates = {obj for obj in canonical_rigs(context.scene)
                          if obj not in visible and obj.library is None and len(obj.users_scene) == 1}
    else:
        candidates = {obj for obj in canonical_rigs(context.scene)
                      if obj.library is None and len(obj.users_scene) == 1}
    users = bpy.data.user_map(subset=list(candidates)) if candidates else {}
    return sorted((obj for obj in candidates if obj.override_library is None
                   and all(isinstance(user, (bpy.types.Collection, bpy.types.Scene))
                           for user in users.get(obj, ()))), key=lambda obj: obj.name)
