# ENTSOG Transparency Platform - real answers (pinned)

Captured 2026-10-02 11:26 UTC with the exact query of `src.data.entsog_client.request_params`
(`indicator=Renomination,Nomination&periodType=hour&from=2026-10-02&to=2026-10-03&limit=-1`), raw bodies unchanged:

| file | pointDirection | HTTP | content |
|---|---|---|---|
| `nl_gate_gasday_2026-10-02.json` | `nl-tso-0001lng-00027entry` | 200 | 24 × Renomination 24 519 718 kWh/h (GTS publishes no hourly Nomination row) |
| `de_whv_zone_gasday_2026-10-02.json` | `de-tso-0009lng-00083entry` | 200 | 24 × Nomination + 24 × Renomination, 9 850 000 kWh/h (WHV1 + WHV2 zone) |
| `fr_dkk_gasday_2026-10-02.json` | `be-tso-0001itp-00519entry,fr-tso-0003lng-00003entry` | 200 | Fluxys DKB leg only (Nomination 10 092 540, Renomination 10 407 540 kWh/h); NaTran leg absent |
| `fr_mtx_gasday_2026-10-02_404.json` | `fr-tso-0003lng-00024entry` | 404 | `{"message":"No result found"}` (NaTran publishes daily values, ex post) |

Gas day 2026-10-02 = 2026-10-02T04:00Z → 2026-10-03T04:00Z. Used by `tests/test_entsog_client.py`; no network in tests.
