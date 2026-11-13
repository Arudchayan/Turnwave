"""Serve the Turnwave UI with a mock state for visual review.

This is a development-only preview. It does not open a microphone, model, or
network connection beyond 127.0.0.1. Run:

  python scripts/ui_preview.py --port 8099
"""
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ui import PAGE  # noqa: E402
from test_ui import TEST_PAGE  # noqa: E402


STATE = {
    "status": "listening",
    "phase": "listening",
    "mic_on": True,
    "mic": "Microphone Array (Realtek)",
    "mic_index": 1,
    "mics": [[1, "Microphone Array (Realtek)"]],
    "mic_devices": [{"index": 1, "name": "Microphone Array (Realtek)", "channels": 2,
                     "default": True, "hostapi": "Windows WASAPI"}],
    "server_ok": True,
    "level": 0.034,
    "floor_mode": "reversible",
    "floor_state": "idle",
    "end_silence_ms": 2000,
    "context_turns": 3,
    "context_limit": 8,
    "context_note": None,
    "eot_enabled": True,
    "eot": {"threshold": 0.90, "first_threshold": 0.95, "last_score": 0.93,
            "last_query_ms": 1100, "queries": 2, "timeout_ms": 2000},
    "eot_error": None,
    "agent_mode": False,
    "agent_phase": None,
    "voice_params": {"temperature": 0.7, "top_k": 40, "top_p": 0.9,
                     "min_p": 0.05, "repeat_penalty": 1.05, "voice": ""},
    "voice_variant_enabled": True,
    "voice_variant": "standard",
    "voice_model_id": "LFM3-Omni-2B-Q4_K_M.gguf",
    "voice_variant_error": None,
    "messages": [
        {"id": 1, "text": "user: What should I focus on this morning?", "sources": []},
        {"id": 2, "text": "assistant: Start with the one thing that unblocks everyone else. "
                          "Your 9:30 review is the anchor; give it a clear owner and a "
                          "single decision, then protect the hour after it for deep work.",
         "sources": []},
        {"id": 3, "text": "user: Can you pull up the weather before I head out?", "sources": []},
        {"id": 4, "text": "assistant: It is 14 degrees and clear now, rising to 19 by "
                          "midday with a light breeze. A jacket is enough; no umbrella needed.",
         "sources": []},
    ],
    "transcript": [
        "user: What should I focus on this morning?",
        "assistant: Start with the one thing that unblocks everyone else.",
        "user: Can you pull up the weather before I head out?",
        "assistant: It is 14 degrees and clear now, rising to 19 by midday.",
    ],
    "transcript_revision": 4,
    "turns": 4,
    "last_ttft": 0.42,
    "last_play_s": 1.05,
    "last_audio_s": 3.8,
    "last_turn_s": 5.1,
    "playback_active": False,
    "active_turn": False,
    "pending_turns": 0,
    "interrupt_candidate": False,
    "eta_first_audio_ms": None,
    "eta_budget_ms": 800,
    "warning": None,
    "error": None,
    "system_health": {
        "available": True, "vram_used_mb": 3520, "vram_total_mb": 4096,
        "temp_c": 78, "power_w": 31.5, "clock_mhz": 1080,
        "utilization_pct": 86,
    },
    "audio_diagnostics": {
        "input_gain": 1.0, "input_drops": 0, "echo_score": 0.08,
        "residual_rejections": 0, "clipped_fraction": 0.0,
        "input_latency_s": 0.02,
        "playback": {"underflows": 0, "max_gap_ms": 4.5},
    },
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body, ctype="text/html; charset=utf-8", status=200):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(PAGE)
        elif self.path == "/testing":
            self._send(TEST_PAGE)
        elif self.path == "/api/state":
            self._send(json.dumps(STATE), "application/json")
        elif self.path == "/api/improve":
            self._send(json.dumps({"status": "idle"}), "application/json")
        else:
            self._send("not found", status=404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self._send(json.dumps({"ok": True}), "application/json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Turnwave UI preview: http://127.0.0.1:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
