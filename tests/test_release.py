"""Check public aggregates and paired metrics without downloading the private data."""

import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean
import unittest

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "results" / "bench_v1"
TABLES = RELEASE / "tables"


def rows(name):
    with (TABLES / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class ReleaseTests(unittest.TestCase):
    def test_protocol_and_run_counts(self):
        import hashlib

        data = json.loads((RELEASE / "protocol.json").read_text(encoding="utf8"))
        payload = json.dumps(data["protocol"], ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        self.assertEqual(digest, data["commitment"])
        summary = json.loads((TABLES / "summary.json").read_text(encoding="utf8"))
        self.assertEqual(summary["protocol"], digest)
        self.assertEqual(summary["instances"], 1200)
        self.assertEqual(summary["main"], sum(int(r["instances"]) for r in rows("families")))
        self.assertEqual(
            summary["reference"],
            sum(int(r["instances"]) for r in rows("episodes") if r["mode"] == "reference"),
        )
        self.assertEqual(
            summary["training_control"], sum(int(r["instances"]) for r in rows("training_control"))
        )
        self.assertEqual(
            summary["full_model_language_checks"], sum(int(r["full_check"]) for r in rows("language"))
        )
        self.assertEqual(summary["language_disagreements"], 0)

    def test_macro_scores(self):
        fs = rows("families")
        self.assertEqual(len(fs), 360)
        self.assertEqual(len(rows("categories")), 72)
        for r in rows("categories"):
            items = [x for x in fs if all(x[k] == r[k] for k in ("split", "method", "category"))]
            self.assertEqual(len(items), 5)
            self.assertAlmostEqual(mean(float(x["target"]) for x in items), float(r["target"]))

    def test_no_reserved_items_in_browser(self):
        raw = (RELEASE / "explorer.html").read_text(encoding="utf8")
        data = json.loads(
            raw.split('<script id="data" type="application/json">')[1].split("</script>")[0]
        )
        self.assertFalse(data["full"])
        self.assertEqual(Counter(x["split"] for x in data["cards"]), {"public": 80, "dev": 120})
        self.assertTrue(all("requests" not in t and "seed" not in t for t in data["cards"]))
        self.assertEqual(len({x["task"] for x in data["cards"]}), 200)
        self.assertEqual(sum(len(x["runs"]) for x in data["cards"]), 2160)
        scores = rows("open_scores")
        self.assertEqual(len(scores), 600)
        for r in scores:
            card = next(t for t in data["cards"] if t["task"] == r["task"])
            observed = [
                x["target"] for x in card["runs"] if x["method"] == r["method"] and x["mode"] == "main"
            ]
            self.assertEqual(len(observed), 3)
            self.assertAlmostEqual(mean(observed), float(r["target"]))

    def test_distinguish_forgetting_and_recovery(self):
        for r in rows("streams"):
            self.assertEqual(
                int(r["history_kept"]),
                int(r["history_eligible"]) - int(r["lost_once"]) + int(r["restored"]),
            )
        for r in rows("composition"):
            self.assertEqual(int(r["end_to_end"]), int(r["joint"]) + int(r["lucky"]))
            self.assertLessEqual(int(r["joint"]), int(r["atomic"]))
            if int(r["atomic"]):
                self.assertAlmostEqual(float(r["conditional"]), int(r["joint"]) / int(r["atomic"]))
            else:
                self.assertEqual(r["conditional"], "")

    def test_extra_workloads(self):
        out = rows("rehearsal")
        for r in out:
            if r["method"] != "protected":
                continue
            other = next(
                q
                for q in out
                if (q["family"], q["split"], q["method"]) == (r["family"], r["split"], "extra_new")
            )
            self.assertEqual(other["sequences_per_instance"], r["sequences_per_instance"])
            self.assertEqual(other["updates"], r["updates"])
            self.assertAlmostEqual(float(r["paired_gap"]), float(r["final"]) - float(other["final"]))
        patches = rows("patches")
        self.assertEqual(len(patches), 80)
        for r in patches:
            if r["model"] != "all":
                continue
            part = [
                q
                for q in patches
                if q["model"] != "all" and all(q[k] == r[k] for k in ("left", "right", "arm"))
            ]
            self.assertEqual(len(part), 3)
            for k in ["pairs", "correct_pair", "singleton_pair_ok", "rephrased", "neighbors_unchanged"]:
                self.assertEqual(int(r[k]), sum(int(v[k]) for v in part))


if __name__ == "__main__":
    unittest.main()
