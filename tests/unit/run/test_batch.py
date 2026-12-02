"""The batch command: a parquet file of records in, each record's taxes out."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from taxmodel.config import interfaces
from taxmodel.frame import build_frame, prepare
from taxmodel.law import indexes
from taxmodel.reporting import heir_inputs, receipts_inputs
from taxmodel.run import batch
from taxmodel.scenario import prepare as scenario_prepare
from taxmodel.scenario import provenance
from taxmodel.taxes import statutory_order

YEAR = 2019
WAGES = 50_000.0
# Dollars added to the primary earner's wages for the marginal rates on wages.
WAGE_INCREMENT = 100.0


def records() -> pd.DataFrame:
    """One single filer and one married couple, each earning $50,000 in wages,
    with every other column the command reads at zero or missing."""
    columns = (set(statutory_order.RECORD_COLUMNS)
               | set(statutory_order.ESTATE_RECORD_COLUMNS)
               | set(build_frame.FRAME_STEP_RECORD_COLUMNS)
               | set(prepare.OVERLAPPING_COLUMNS))
    columns -= batch.MADE_BY_THE_MODEL | set(prepare.DRAW_COLUMNS)
    frame = pd.DataFrame({name: np.zeros(2) for name in sorted(columns)})
    frame["id"] = np.array([11, 22], dtype=np.int64)
    frame["filing_status"] = [1.0, 2.0]
    frame["weight"] = 1.0
    frame["filer"] = 1.0
    frame["age1"] = 45.0
    frame["age2"] = [np.nan, 45.0]
    for name in ("blind2", "dep_age1", "dep_age2", "dep_age3", "divorce_year"):
        if name in frame:
            frame[name] = np.nan
    frame["wages"] = WAGES
    frame["wages1"] = WAGES
    return frame


@pytest.mark.usefixtures("macro_root")
def test_batch_writes_one_row_per_record(tmp_path):
    source = tmp_path / "records.parquet"
    out = tmp_path / "taxes.parquet"
    records().to_parquet(source, index=False)

    batch.main(["--records", str(source), "--year", str(YEAR), "--out", str(out),
                "--commit", "test", "--wage-increment", str(WAGE_INCREMENT)])

    taxes = pd.read_parquet(out)
    assert list(taxes["id"]) == [11, 22]
    assert not taxes.isna().any().any()
    # A single filer with $50,000 of wages owes income tax, and both earners
    # owe payroll tax.
    assert taxes.loc[0, "liab_iit_net"] > 0
    assert (taxes["liab_pr"] > 0).all()
    # Marginal rates on wages, income and payroll tax together, lie between
    # zero and one.
    total = taxes["mtr_wages_iit"] + taxes["mtr_wages_payroll"]
    assert ((total > 0) & (total < 1)).all()

    manifest = json.loads((tmp_path / "taxes.parquet.manifest.json").read_text())
    assert manifest["law_year"] == YEAR
    assert manifest["records"] == 2
    assert manifest["missing_values_in_outputs"] == {}
    law_values = manifest["law_values_by_filing_status"]
    assert list(law_values) == list(batch.MANIFEST_LAW_VALUES)
    for values in law_values.values():
        assert len(values) == 4
    assert all(v > 0 for v in law_values["std.value"])
    assert all(v > 0 for v in law_values["ctc.value_young1"])


def test_batch_refuses_records_missing_a_column(tmp_path):
    source = tmp_path / "records.parquet"
    records().drop(columns="filing_status").to_parquet(source, index=False)
    with pytest.raises(ValueError, match="lacks columns"):
        batch.main(["--records", str(source), "--year", str(YEAR),
                    "--out", str(tmp_path / "taxes.parquet")])


def test_zero_draws_are_all_zero():
    ids = np.array([11, 22, 33], dtype=np.int64)
    zero = batch.record_draws(ids, prepare.DEFAULT_SEED, zero=True)
    keyed = batch.record_draws(ids, prepare.DEFAULT_SEED, zero=False)
    assert list(zero["id"]) == list(ids)
    assert (zero[list(prepare.DRAW_COLUMNS)] == 0).all().all()
    assert (keyed[list(prepare.DRAW_COLUMNS)] > 0).all().all()


def test_batch_runs_without_the_cluster(tmp_path, monkeypatch):
    """With --bundled-macro the command reads no upstream publication."""
    def no_cluster(*args, **kwargs):
        raise AssertionError("the batch command asked for an upstream publication on the cluster")

    for module in (interfaces, provenance, scenario_prepare, heir_inputs, receipts_inputs):
        monkeypatch.setattr(module, "interface_root", no_cluster)
    source = tmp_path / "records.parquet"
    out = tmp_path / "taxes.parquet"
    records().to_parquet(source, index=False)

    batch.main(["--records", str(source), "--year", str(YEAR), "--out", str(out),
                "--bundled-macro", "--zero-draws"])

    taxes = pd.read_parquet(out)
    assert list(taxes["id"]) == [11, 22]
    assert not taxes.isna().any().any()
    assert taxes.loc[0, "liab_iit_net"] > 0
    manifest = json.loads((tmp_path / "taxes.parquet.manifest.json").read_text())
    assert manifest["index_table"] == str(indexes.BUNDLED_MACRO_PROJECTIONS)
    assert manifest["draw_seed"] == "all draws zero"


def test_bundled_macro_matches_the_pinned_publication(macro_root):
    """The copy in resources gives the same index table as the pinned vintage.
    This fails after a repin until the copy is refreshed."""
    bundled = indexes.derive_index_table(indexes.BUNDLED_MACRO_PROJECTIONS)
    pinned = indexes.derive_index_table(macro_root)
    pd.testing.assert_frame_equal(bundled, pinned, check_exact=True)


def test_manifest_law_values_read_all_five_keys_from_bound_calculator_law():
    """All five manifest keys come off the bound calculator law with exact filing-status values."""
    from taxmodel.scenario import law_by_year, provenance
    from tests.conftest import CONFIG_ROOT, INDEX_TABLE

    scenario = provenance.load_scenario([YEAR], CONFIG_ROOT, INDEX_TABLE)
    annual = law_by_year.bind_annual_laws(scenario.values, scenario.years, [YEAR]).by_year[0]
    got = batch.manifest_law_values(annual.calculator)

    assert list(got) == [
        "std.value",
        "item.salt_limit",
        "ctc.need_ssn",
        "ctc.value_young1",
        "amt.exempt",
    ]
    expected_fields = {
        "std.value": "std.value",
        "item.salt_limit": "item.salt_limit",
        "ctc.need_ssn": "ctc.need_ssn",
        "ctc.value_young1": "ctc.value_young",
        "amt.exempt": "amt.exempt",
    }
    for key, compiled_field in expected_fields.items():
        expected = [float(v) for v in scenario.values[compiled_field][0, :, 0]]
        assert got[key] == expected
