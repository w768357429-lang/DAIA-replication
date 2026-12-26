import json

for tag, f in [("dp", "runs/seed_eval_dp_tv.json"), ("neu", "runs/seed_eval_neu_tv.json")]:
    d = json.load(open(f))
    g = {}
    for r in d:
        if r["mode"] != "longtail":
            continue
        g[r["strategy"]] = r
    n, l, o = g["naive"]["f1"], g["lag"]["f1"], g["oracle"]["f1"]
    gain, head = l - n, o - n
    print(f"{tag}: naive={n:.3f} lag={l:.3f} oracle={o:.3f} "
          f"gain={gain:+.3f} head={head:.3f} eta={gain / head * 100:.1f}%")
    for s in ("naive", "lag", "oracle"):
        r = g[s]
        print(f"   {s:6s} P={r['precision']:.3f} R={r['recall']:.3f} "
              f"fp/img={r['fp_per_img']} thr={r['thr']}")