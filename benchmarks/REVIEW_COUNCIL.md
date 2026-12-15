# December 15 review council

Twelve independent read-only subagents reviewed the research snapshot later
pushed at `5be90df`. Each reviewed its assigned part of the repository without
seeing the other reviews. The orchestrator separately checked the private run
manifests, reran the notebook verification, reproduced the benchmark scorer
control, and ran the tests. The reviewers did not access private recordings
or outputs, run models, or verify Windows behavior directly.

## Findings

1. **Task state:** The original single-coordinator test rejected stale
   tickets, but an older instance could overwrite a newer checkpoint. The
   follow-up rejects changes against an out-of-date checkpoint in the same
   coordinator process. An injected failure still tests event order rather
   than real deadline enforcement.
2. **Citation integrity:** The fixtures check hashes, locators, and exact
   quotes. They do not establish semantic support. The sidecar export could
   fail after marking a task complete; the follow-up persists claim spans and
   citation details with the task so a missing or outdated export can be rebuilt.
3. **Simulation design:** The five scenarios and 17 checks are a regression
   rehearsal. They do not measure independent accuracy, autonomous source
   selection, latency, or actual cancellation of work.
4. **Product routing:** The real `Assistant` routes the matched typed and
   ASR-stubbed requests to `Asia/Tokyo`. The tool, ASR, and speech remain
   controlled inputs. The ordinary conversation assertion now checks that no
   tool was selected.
5. **Cancellation:** The original Stop test could check too early. It now
   waits for the old generation to finish before asserting silence from the
   fake TTS. The later result's playback is suppressed in these cases. The
   real network transport can still be busy, and the reviewer identified
   untested handoff windows around transcript updates and cover audio.
6. **Audio protocol:** The client sends original mono PCM frames without gold
   labels. It uploads the audio without real-time pacing; decoded output
   presence cannot measure microphone timing or what a listener heard.
7. **VoiceBench scoring:** The six fixed rows exercise the adapter. The
   upstream MCQ score includes seeded guesses for unparsed answers. Scores
   from partial text and failed routes must stay distinct from end-to-end
   outcomes. Full split coverage would be required for a full-suite claim.
8. **External benchmark comparability:** Full-Duplex-Bench v3 was run on
   upstream fixtures, including the date-format failure. DeepResearch Bench II
   rubrics are staged; BrowseComp-Plus and InteractionBench remain planned
   comparators. There is no Turnwave leaderboard score from this work.
9. **Windows memory:** The prior successful voice work started above 12 GiB
   and had no peak-commit time series. Previous blocked preflights do not
   establish where the model would run. The follow-up saw the active run cross
   the 8 GiB abort floor despite starting above 12 GiB, and identified a
   shutdown control gap. The launcher now checks ownership before signalling,
   escalates when needed, and checks both the owned group and the port.
10. **WSL launcher:** The cleanest near-term storage comparison holds model
    bytes and the Linux CUDA runner constant and changes only the model
    directory. A native Windows CUDA build would be a separate runtime
    candidate; the installed native CPU build cannot show equivalent GPU fit.
11. **Reproducibility:** The scripted JARVIS outcomes can be rerun; task IDs
    and artifact hashes change. The checked-in notebook verifies existing
    artifacts. An upstream scorer smoke on a fixed slice is not a published
    benchmark result.
12. **Release claims:** Keep the stock prompt and keep the research workflow
    in evaluation. The next product-level evidence is a matched spoken and
    typed correction during a real delayed lookup, followed by a checked brief
    and audible stop/acknowledgment measurements.

See the [experiment ledger](../EXPERIMENTS.md), [research plan](JARVIS_RESEARCH_PLAN.md),
and [commit guard protocol](LAPTOP_PERFORMANCE_PLAN.md#commit-guard-diagnostic).
