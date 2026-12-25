import showcase


def test_missing_and_partial_data(tmp_path):
    page = showcase.build(tmp_path)
    assert "<polyline" not in page and "not run yet" in page.split("Trained-policy evaluation")[1]

    (tmp_path / "so101").mkdir()
    (tmp_path / "so101/train.log").write_text(
        " 0%| | 10/100 [00:01]\n{'loss': 1.5, 'x': 1}\n 0%| | 20/100 [00:02]\n{'loss': 0.5, 'x': 1}\n{'loss': 0.")
    (tmp_path / "so101/eval_results.jsonl").write_text('{"seed": 1, "note": "<script>"}\n{"se')
    assert showcase.parse_log((tmp_path / "so101/train.log").read_text()) == ([(10, 1.5), (20, 0.5)], 20, 100)
    page = showcase.build(tmp_path)
    assert "<polyline" in page and "in progress" in page
    assert "&lt;script&gt;" in page and "<script>" not in page


def test_unreviewed_image_is_left_out(tmp_path, monkeypatch):
    rel = "x.png"
    monkeypatch.setattr(showcase, "REVIEWED", {rel: "0" * 64})
    (tmp_path / rel).write_bytes(b"different picture")
    assert "Human demo, top view" not in showcase.build(tmp_path)
