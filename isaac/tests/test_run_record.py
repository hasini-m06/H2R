"""sim/run_record.py on synthetic traces, and groot/serve.sh's checkpoint sidecar with stand-ins. No Isaac, no GPU."""
import hashlib
import importlib.util
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ISAAC = Path(__file__).resolve().parents[1]
sys.path.append(str(ISAAC / "sim"))
HAS_NUMPY = bool(importlib.util.find_spec("numpy"))
if HAS_NUMPY:
    import numpy as np

    import run_record

OFF = (0.016, 0.19, -0.004)
BINS = {"red": (-0.16, 0.37), "blue": (0.0, 0.37), "yellow": (0.16, 0.37)}
START, REST = (0.1, 0.22, 1.005), 1.005


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class Tracker(unittest.TestCase):
    """One red cube, the left hand."""

    def play(self, trace, bins=BINS):
        """trace: (cube xyz, hand closure, cube xyz the grasp point is at; None = on the cube)."""
        t = run_record.Tracker(["red"], bins, OFF, 0.05, 1.07)
        for step, (cube, closure, hand) in enumerate(trace):
            wrist = np.array(cube if hand is None else hand) - OFF
            ok = [bool(bins) and np.abs(np.array(cube[:2]) - bins["red"]).max() < 0.05 and cube[2] < 1.02]
            t.update(step, np.array([cube]), np.array([wrist, (9, 9, 9)]), (closure, 0.0), ok, [True])
        return t, t.finish(len(trace), np.array([trace[-1][0]]), ok)

    def carry(self, end):
        """Grab, lift, then let go with the cube ending at `end`."""
        up = (START[0], START[1], 1.15)
        return [(START, 0.0, None), (START, 1.0, None), (up, 1.0, None), ((*end[:2], 1.15), 1.0, None)] + [
            (end, 0.0, (*end[:2], 1.2))] * 20

    def kinds(self, t):
        return [e["type"] for e in t.events]

    def test_placed(self):
        t, labels = self.play(self.carry((*BINS["red"], 1.01)))
        self.assertEqual((labels, t.attempts, t.drops, self.kinds(t)), ([None], [1], 0, ["grasp", "release", "place"]))
        self.assertTrue(run_record.verified_pick_place(t.events, "red", True))

    def test_wrong_bin(self):
        t, labels = self.play(self.carry((*BINS["blue"], 1.01)))
        self.assertEqual((labels, t.drops, self.kinds(t)), (["wrong bin"], 0, ["grasp", "release", "wrong_bin"]))

    def test_dropped(self):
        t, labels = self.play(self.carry((0.1, 0.25, REST)))
        self.assertEqual((labels, t.attempts, t.drops, self.kinds(t)), (["dropped"], [1], 1, ["grasp", "release", "drop"]))

    def test_bin_placement_without_grasp_is_not_a_verified_pick_and_place(self):
        t = run_record.Tracker(["red"], BINS, OFF, 0.05, 1.07)
        t.finish(10, np.array([(*BINS["red"], 1.01)]), [True])
        self.assertEqual(self.kinds(t), ["place"])
        self.assertFalse(run_record.verified_pick_place(t.events, "red", True))

    def test_a_later_disturbance_invalidates_the_earlier_verified_place(self):
        events = [{"t": 1, "type": "grasp", "cube": "red", "cube_index": 0},
                  {"t": 2, "type": "release", "cube": "red", "cube_index": 0},
                  {"t": 3, "type": "place", "cube": "red", "cube_index": 0},
                  {"t": 4, "type": "disturb", "cube": "red", "cube_index": 0}]
        self.assertFalse(run_record.verified_pick_place(events, "red", True, 0))

    def test_closure_projection_and_model_provenance_fail_closed(self):
        opened, closed = np.zeros(4), np.array([1.0, 2.0, 0.0, -1.0])
        np.testing.assert_allclose([run_record.closure_fraction(opened, opened, closed),
                                    run_record.closure_fraction(closed * 0.8, opened, closed)], [0.0, 0.8])
        record = {"mode": "model", "policy": {"kind": "groot", "name": "trained"},
                  "checkpoint": {"name": "control/checkpoint-10", "sha256": "a" * 64}, "git": {"sha": "b" * 40},
                  "args": ["--groot", "127.0.0.1:5555"], "policy_action_count": 3,
                  "initial_state": {"verification": {"verified": True}}, "final_positions": {"cube_red": [0, 0, 1]},
                  "cubes": [{"color": "red", "final_position": [0, 0, 1]}], "events": []}
        self.assertIsNone(run_record.validate_model_provenance(record))
        wrong_mode = {**record, "mode": "scripted"}
        self.assertIn("not a model", run_record.validate_model_provenance(wrong_mode))
        no_hash = {**record, "checkpoint": {"name": "checkpoint-10"}}
        self.assertIn("SHA-256", run_record.validate_model_provenance(no_hash))
        no_actions = {**record, "policy_action_count": 0}
        self.assertIn("get_action", run_record.validate_model_provenance(no_actions))
        with tempfile.TemporaryDirectory() as d:
            missing = {**record, "simulator": "isaac", "checkpoint": None}
            with self.assertRaisesRegex(ValueError, "checkpoint name"):
                run_record.write(missing, root=d)

    def test_initial_state_reset_checks_verify_idle_robot_cubes_and_bins(self):
        state = np.zeros(38, dtype=float)
        state[0:3], state[3:7], state[7:10], state[10:14] = [0, 0, 1], [0, 0, 0, 1], [0.2, 0, 1], [0, 0, 0, 1]
        cubes = {"red": np.array([0, 0, 1.01])}
        bins = {"red": np.array([0.1, 0.2, 0.98])}
        snapshot = run_record.initial_state_record(state, [0, 0, 0], [0, 0, 0, 1], state,
                                                   cubes, cubes, bins, bins)
        self.assertTrue(snapshot["verification"]["verified"])
        wrong = run_record.initial_state_record(state, [0, 0, 0], [0, 0, 0, 1], state,
                                                {"red": [0.1, 0, 1.01]}, cubes, bins, bins)
        self.assertFalse(wrong["verification"]["verified"])
        self.assertFalse(wrong["verification"]["cubes_match_layout"])

    def test_slipping_out_of_a_shut_hand_is_a_drop(self):
        t, labels = self.play([(START, 0.0, None), (START, 1.0, None), ((0.1, 0.22, 1.15), 1.0, None)]
                              + [(START, 1.0, (0.1, 0.3, 1.2))] * 20)
        self.assertEqual((labels, t.drops), (["dropped"], 1))

    def test_missed_grip_retried_and_hysteresis(self):
        empty = (0.1, 0.22, 1.2)  # the hand rises without the cube
        trace = [(START, 0.0, None), (START, 1.0, None), (START, 0.45, None), (START, 1.0, None),
                 (START, 1.0, empty), (START, 0.0, empty), (START, 1.0, None), (START, 0.0, empty)]
        t, labels = self.play(trace)
        self.assertEqual((labels, t.attempts, t.drops, self.kinds(t)), (["missed grip"], [2], 0, ["miss", "miss"]))

    def test_unfinished(self):
        for trace in ([(START, 0.0, None)],  # never tried
                      [(START, 1.0, (0.3, 0.3, 1.1))],  # shut the hand far from the cube
                      self.carry((*BINS["red"], 1.01))[:4]):  # still held
            self.assertEqual(self.play(trace)[1], ["unfinished"])

    def test_stack_has_no_wrong_bin(self):
        self.assertEqual(self.play(self.carry((*BINS["blue"], 1.01)), bins=None)[1], ["dropped"])

    def test_teleported_cube_forgets_its_state(self):
        t, _ = self.play(self.carry((0.1, 0.25, REST)))
        t.reset(0)
        self.assertEqual(t.finish(99, np.array([START]), [False]), ["unfinished"])
        self.assertEqual((t.attempts, t.drops), ([1], 1))


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class Fields(unittest.TestCase):
    def test_source(self):
        lineage = {"source_seed": 20007, "clip_id": "/home/someone/clips/a", "jittered": True, "held_out": True}
        self.assertEqual(run_record.source({"lineage": lineage}, 22000),
                         {"clip_id": "a", "source_seed": 20007, "jittered": True, "held_out": True})
        for lay in ({}, {"lineage": {**lineage, "clip_id": None}}, {"lineage": lineage, "judge": True}):
            self.assertIsNone(run_record.source(lay, 9000))

    def test_args_lose_absolute_paths(self):
        self.assertEqual(run_record.public_args(["--record", "/home/a/raw", "--policy=/x/y.pt", "--tag", "t"]),
                         ["--record", "raw", "--policy=y.pt", "--tag", "t"])


@unittest.skipUnless(HAS_NUMPY and os.name != "nt", "numpy not installed, or Windows")
class Sidecar(unittest.TestCase):
    def test_serve_sh_records_the_weights_hash(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            ckpt = tmp / "human/checkpoint-10"
            ckpt.mkdir(parents=True)
            modality = '{"processor_kwargs": {"modality_configs": {"new_embodiment": 1}}}'
            for name, text in (("config.json", "{}"), ("processor_config.json", modality), ("optimizer.pt", "no"),
                               ("statistics.json", '{"new_embodiment": 1}'), ("model.safetensors", "weights")):
                (ckpt / name).write_text(text)
            repo = tmp / "gr00t"
            server = repo / "gr00t/eval/run_gr00t_server.py"
            server.parent.mkdir(parents=True)
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            server.write_text(f"import sys\nsys.path.append({str(ISAAC / 'sim')!r})\nimport run_record\n"
                              f"print(run_record.served_checkpoint('127.0.0.1:{port}'))\n"
                              f"print(run_record.served_checkpoint('10.0.0.1:{port}'))\n")
            git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
            for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "x"]):
                subprocess.run([*git, *args], check=True)
            (ckpt / "gr00t_ref.txt").write_text(subprocess.check_output([*git, "rev-parse", "HEAD"], text=True))
            env = {**os.environ, "GROOT_PYTHON": sys.executable, "GROOT_REPO": str(repo), "PORT": str(port),
                   "CODERED_SERVERS": str(tmp / "servers")}
            r = subprocess.run(["bash", ISAAC / "groot/serve.sh", ckpt], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stderr)
            want = {"name": "human/checkpoint-10", "sha256": hashlib.sha256(b"weights").hexdigest()}
            self.assertEqual(r.stdout.splitlines()[-2:], [str(want), "None"], r.stdout + r.stderr)
            # the server has exited: its sidecar no longer speaks for that port
            self.assertIsNone(run_record.served_checkpoint(f"127.0.0.1:{port}", tmp / "servers"))


if __name__ == "__main__":
    unittest.main()
