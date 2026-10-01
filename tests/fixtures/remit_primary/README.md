# Fixtures - alt-data module 4 (direct primary REMIT sources)

All files are pinned by SHA-256 in `tests/test_eex_direct_remit.py`. Never edit them; add a new file instead.

| File | Provenance |
|---|---|
| `nordpool/nordpool_message_<id8>_v<n>.json` | Verbatim answers of `GET https://ummapi.nordpoolgroup.com/messages/{messageId}/{version}`, fetched 2026-10-01 07:32 UTC with the research user agent. FI production UMMs that the TP backfill messages below refer to (Olkiluoto 3 trip of 2026-09-09, Alholmens B2, Vuosaari B4/B5/B6), plus Loviisa 2 (production-unit level, planned) and Karahka wind (dismissed). |
| `nordpool/nordpool_listing_2026-09-09T16.json` | Verbatim `GET /messages?limit=50&includeOutdated=true&messageTypes=1&publicationStartDate=2026-09-09T16:00:00Z&publicationStopDate=2026-09-09T18:00:00Z` (listing envelope `items` / `total`, outdated versions included). |
| `nordpool/nordpool_rss_head6_2026-10-01T0732Z.xml` | The first six `<item>` elements of `https://ummrss.nordpoolgroup.com/messages/` as delivered at 2026-10-01 07:32 UTC (bytes unchanged, incl. the UTF-8 BOM), the feed closed after the sixth item with `</channel></rss>`. |
| `entsoe_tp_fi_a54_2026-08-24_09-23.jsonl` | The seven FI records of the TP backfill (`data/remit/backfill/umm_events_A80_A54_backfill.jsonl`, vintage 2026-09-30) with `timestamp_published ≥ 2026-08-01`, lines unchanged. |
| `eex/eex_userguide_v008_nonusability_record.json` | The `NonUsabilityGenerationPower` example record of *EEX Transparency Data - API User Guide* v008 (2025-08-19) §7.3, field by field. The guide documents single records only - the response envelope is unknown. |
| `eex/eex_userguide_v008_nonusability_row.xml` | The §7.4 XML `<Row>` of the same record. The guide abbreviates `CapacitySeries` in the XML listing ("…"); the full series of §7.3 is used. |

Note: the EEX example is not additive (installed 108 MW, available 18 MW, NUM 42 MW); the client therefore treats
`NUMCapacity` as authoritative and keeps the reported `AvailableCapacity` separately.
