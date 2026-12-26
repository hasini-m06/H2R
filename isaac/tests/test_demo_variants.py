import sys
import unittest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "sim"))
from demo_variants import with_variants  # noqa: E402


class Variants(unittest.TestCase):
    def test_lineage_order_and_holdout(self):
        demo = {str(20000 + i): {"clip_id": f"clip{i}", "bins": [["red", 0, 0.37]], "pick_order": ["blue", "red", "yellow"],
                                 "cubes": [["red", -0.18, 0.19], ["blue", 0.0, 0.26], ["yellow", 0.18, 0.22]]}
                for i in range(9)}
        out = with_variants(demo)
        train = [v for s, v in out.items() if 21000 <= int(s) < 22000]
        test = [v for s, v in out.items() if int(s) >= 22000]
        self.assertEqual((len(train), len(test)), (196, 14))
        self.assertEqual({v["lineage"]["source_seed"] for v in train}, set(range(20000, 20007)))
        self.assertEqual({s for s in ("20006", "20007", "20008") if out[s]["lineage"]["held_out"]}, {"20007", "20008"})
        self.assertEqual({v["lineage"]["source_seed"] for v in test}, {20007, 20008})
        for v in train + test:
            src = demo[str(v["lineage"]["source_seed"])]
            self.assertEqual((v["bins"], v["pick_order"]), (src["bins"], src["pick_order"]))
            for (_, x, z), (_, x0, z0) in zip(v["cubes"], src["cubes"]):
                self.assertTrue(abs(x - x0) < 0.013 and abs(z - z0) < 0.013 and -0.18 <= x <= 0.18 and 0.19 <= z <= 0.26)
        self.assertEqual(out, with_variants(demo))  # seeded
        judge = {"cubes": demo["20000"]["cubes"], "bins": demo["20000"]["bins"], "judge": True}
        self.assertEqual(with_variants({**demo, "30000": judge}), {**out, "30000": judge})
        self.assertEqual(with_variants({"30000": judge}), {"30000": judge})


if __name__ == "__main__":
    unittest.main()
