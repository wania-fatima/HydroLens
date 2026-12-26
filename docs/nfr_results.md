# Non-functional requirement checks (2026-12-26)

Measured on the running Docker system (laptop: Intel CPU, no GPU; UniMamba `unimamba-epoch81` on the CPU) with
`backend/scripts/nfr_check.py` (100-image batch + 5 simultaneous users, over HTTPS) and by hand.

| Requirement | Target | Result | |
|---|---|---|---|
| REL-1 | >= 95% of >= 100 valid images processed | **100 / 100 (100%)**, 0 failed | ✅ |
| REL-5 | expired enhanced image rebuilt identically | cached PNG deleted -> rebuilt on request, **pixel-identical** (max difference 0) | ✅ |
| PER-5 | 95% of single-image results within 10 s (GPU server) | CPU laptop: model 635 ms mean, 922 ms 95th percentile; upload -> result 5.8 s mean, 8.4 s max with 5 users sharing the queue | ✅ (even on CPU) |
| PER-7 | >= 5 simultaneous users, no failed requests | 5 users x 2 images + history at the same time: **0 failed requests**; upload 0.31 s, history 0.08 s mean | ✅ |
| SEC-6 | traffic protected from interception | HTTPS (TLS 1.2/1.3, verified TLS 1.3), http -> https redirect, HSTS, refresh cookie `Secure` + `HttpOnly` + `SameSite=Strict`; self-signed certificate on localhost | ✅ |
| POR-1 | deployable with Docker in 30 min | [deployment_guide.md](deployment_guide.md); timing by a new person still to do | 🟡 |
| POR-2 | latest Chrome, Edge, Firefox | Chrome checked; Edge and Firefox still to check by hand | 🟡 |
| USE-3 | >= 90% of >= 5 test users upload + export unaided | user test still to do | ⏳ |

Raw output of the script:

### Non-functional checks against https://localhost:3443 (2026-12-26 13:26)

## REL-1 / PER-5: one batch through the running system

- Images sent: 100; accepted: 100; rejected at upload: 0
- **Completed: 100 / 100 (100.0%)**, failed: 0, unfinished: 0 -> REL-1 (>= 95%): **met**
- Batch time: 141.2 s for 100 images (1.41 s per image, queue included)
- Model time per image (CPU): mean 635 ms, 95th percentile 922 ms, max 1373 ms
- Detections per image: mean 3.0, images with none: 35
- Batch id 7 (left in the account's history; delete it there if not wanted)

## PER-7: 5 simultaneous users

- 5 users signed in separately, each uploaded and processed 2 images and loaded the history at the same time (10 images, 16.6 s in total)
- **Failed requests: 0** -> PER-7: **met**
- Upload response: mean 0.31 s, max 0.73 s; history page: mean 0.08 s, max 0.15 s; upload done -> result shown (shared CPU queue): mean 5.84 s, max 8.38 s

