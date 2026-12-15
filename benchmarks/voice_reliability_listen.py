"""Prepare an audio-only listening page from the verified blind review packet."""

import argparse
import json
from pathlib import Path
import re
import shutil

from benchmarks.voice_reliability import sha256


def prepare(packet, out):
    manifest_bytes = (packet / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    members = {entry["path"]: entry for entry in manifest["files"]}
    items = []
    for entry in manifest["audio"]:
        name = entry["id"]
        if not re.fullmatch(r"AUDIO-\d{3}", name):
            raise ValueError(f"Invalid listening ID: {name}")
        packet_name, wav_name = f"{name}.json", f"{name}.wav"
        if (entry["packet"], entry["wav"]) != (packet_name, wav_name):
            raise ValueError(f"Unexpected file names for {name}")
        details = {}
        for filename in (packet_name, wav_name):
            entry_hash = members[filename]
            payload = (packet / filename).read_bytes()
            if len(payload) != entry_hash["bytes"] or sha256(payload) != entry_hash["sha256"]:
                raise ValueError(f"Listening packet does not match the manifest: {filename}")
            details[filename] = entry_hash["sha256"]
        item = json.loads((packet / packet_name).read_bytes())
        if (set(item) != {"schema", "kind", "id", "reference_words", "fact_rubric"}
                or item["kind"] != "audio" or item["id"] != name):
            raise ValueError(f"Expected a blinded audio item: {name}")
        items.append({
            "id": name, "wav": wav_name, "packet_sha256": details[packet_name],
            "wav_sha256": details[wav_name], "prompt": item["reference_words"],
            "facts": item["fact_rubric"]["required_facts"],
        })
    if len(items) != manifest["counts"]["audio"] or len({item["id"] for item in items}) != len(items) or not items:
        raise ValueError("Listening roster is empty, duplicated, or incomplete")
    template = Path(__file__).with_name("voice_reliability_listen.html").read_text(encoding="utf8")
    data = json.dumps({"manifest_sha256": sha256(manifest_bytes), "items": items}).replace("<", "\\u003c")
    out.mkdir(parents=True, exist_ok=False)
    for item in items:
        shutil.copyfile(packet / item["wav"], out / item["wav"])
    path = out / "index.html"
    path.write_text(template.replace("__PACKET_DATA__", data), encoding="utf8")
    return path, len(items)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new private output directory")
    args = parser.parse_args(argv)
    try:
        path, count = prepare(args.packet, args.out)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(f"Prepared {count} verified listening items: {path}")


if __name__ == "__main__":
    main()
