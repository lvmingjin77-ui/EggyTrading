# A-Share Data Source Refactor Implementation Plan

> For Hermes: Use subagent-driven-development skill to implement this plan task-by-task.

Goal: Replace the legacy A-share import path with a cleaner Tushare-first dataset ingestion flow that keeps the persistence contract stable while improving dataset content, metadata, and test coverage.

Architecture: Keep the repository/database contract centered on ImportedDataset so backtests do not need to change. Refactor the Tushare provider into a small set of clear fetch/normalize helpers, trim ImportService duplication with one persistence helper, and enrich import responses with useful dataset profile metadata instead of defensive boilerplate.

Tech Stack: Python 3.11, FastAPI/Pydantic, sqlite3, pandas, Tushare, pytest.

---

### Task 1: Add focused backend tests for A-share import contracts

Objective: Pin the provider/repository/service behaviors that must survive the refactor.

Files:
- Create: `backend/tests/conftest.py`
- Create: `backend/tests/providers/test_tushare_provider.py`
- Create: `backend/tests/repositories/test_market_data_repository.py`
- Create: `backend/tests/services/test_import_service.py`
- Modify: `backend/requirements.txt`

Steps:
1. Add pytest to `backend/requirements.txt`.
2. Write repository round-trip and dedupe tests first.
3. Run the targeted tests and verify they fail because tests/files do not exist yet.
4. Add provider tests with a fake `tushare` module/client.
5. Add import-service seam test.

Verification:
- `pytest backend/tests/repositories/test_market_data_repository.py -q`
- `pytest backend/tests/providers/test_tushare_provider.py -q`
- `pytest backend/tests/services/test_import_service.py -q`

### Task 2: Refactor A-share Tushare ingestion into a clean provider

Objective: Replace the old monolithic A-share provider with a simpler Tushare-first implementation that produces a richer dataset using the existing ImportedDataset contract.

Files:
- Modify: `backend/app/providers/tushare_provider.py`

Steps:
1. Keep `fetch_dataset(request)` as the public contract.
2. Break implementation into small helpers for:
   - client creation
   - universe fetch
   - per-symbol market data fetch
   - financial/event normalization
   - trade calendar fetch
   - benchmark fetch
   - dataset-note/profile assembly
3. Preserve existing core outputs required by repository/backtest:
   - instruments
   - trade_calendar
   - daily_bars
   - daily_basics
   - financial_indicators
   - events
   - index_bars
4. Improve dataset notes so the imported dataset tells the user what was actually fetched.

Verification:
- `pytest backend/tests/providers/test_tushare_provider.py -q`

### Task 3: Simplify import orchestration and enrich import response

Objective: Remove repetitive A-share import plumbing and return a more informative dataset summary after import.

Files:
- Modify: `backend/app/schemas.py`
- Modify: `backend/app/services/import_service.py`
- Modify: `backend/app/api/routes.py`
- Modify: `backend/app/services/factory.py` (only if needed)

Steps:
1. Add a compact `DatasetProfile`/equivalent response model for import-time feedback.
2. Extract one internal persistence helper in ImportService to avoid five copies of the same save/summary/response flow.
3. Keep `/data/import/tushare` working for compatibility, but make it return the richer import response.
4. Do not add extra fallback providers or broad cross-market abstractions.

Verification:
- `pytest backend/tests/services/test_import_service.py -q`

### Task 4: Run integration smoke test against real Tushare token

Objective: Verify the refactored A-share data source can ingest a real dataset into the local sqlite database.

Files:
- Modify: `backend/.env` (set `TUSHARE_TOKEN` if needed)

Steps:
1. Ensure `TUSHARE_TOKEN` is present in `backend/.env`.
2. Run a small real import for a few A-share symbols and a short date range.
3. Confirm the dataset is saved and visible through repository/API summary calls.

Verification:
- `pytest backend/tests -q`
- Real import command or API call returns a dataset id.
- Dataset detail shows non-zero bars and benchmark coverage.
