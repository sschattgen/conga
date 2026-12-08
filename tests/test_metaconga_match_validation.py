"""Integration tests for the early cross-flag validation block added to
`scripts/run_conga.py` by the metaconga-match-integration feature
(design Component 6, Requirements 6, 7).

`scripts/run_conga.py` builds its parser and runs its validation logic
at module level, so each case is exercised as a subprocess, matching the
convention in tests/test_organism_cli_choices.py and
tests/test_metaconga_match_cli_flags.py.

Each test supplies the minimal set of flags needed to reach the specific
check under test; later pipeline stages (missing GEX/clones data) are
expected to fail afterward for unrelated reasons once a case is NOT
supposed to be blocked by validation -- those cases only assert that the
specific `sys.exit` under test did NOT fire, not that the whole pipeline
succeeds.
"""

import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_CONGA_SCRIPT = REPO_ROOT / 'scripts' / 'run_conga.py'


def _run_script(args, cwd=None, timeout=120):
    cmd = [sys.executable, str(RUN_CONGA_SCRIPT)] + args
    return subprocess.run(cmd, capture_output=True, text=True,
                           cwd=cwd or str(REPO_ROOT), timeout=timeout)


class TestNoMutualExclusionWithBatchIntegration:
    """--match_metaconga_aaclusters does not imply the Fixed_HVG_Pathway,
    so combining it with the Full_Integration_Pathway (--batch_key +
    --batch_integration_method) must NOT be rejected.

    Both DEG paths inside find_aacluster_matches read adata.raw --
    get_cdr3aa_bias_deg_scores indexes adata.raw.X directly, and
    _find_degs_for_subset calls sc.tl.rank_genes_groups, which defaults
    to use_raw=True when adata.raw is present -- and adata.raw keeps the
    full gene set regardless of which HVG/batch pathway produced
    X_pca_gex and clusters_gex.
    """

    def test_aaclusters_with_batch_integration_is_allowed(self, tmp_path):
        result = _run_script([
            '--match_metaconga_aaclusters', 'cd4',
            '--subset_to_CD4_cells',
            '--organism', 'human',
            '--batch_key', 'batch',
            '--batch_integration_method', 'harmony',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert 'mutually exclusive' not in combined

    def test_explicit_force_variable_genes_still_mutually_exclusive(self, tmp_path):
        """Negative control: the pre-existing --force_variable_genes vs.
        batch-integration mutual exclusion is untouched -- only its
        metaconga-specific extension was removed."""
        genes_file = tmp_path / 'my_genes.txt'
        genes_file.write_text('GENE1\nGENE2\n')

        result = _run_script([
            '--match_metaconga_aaclusters', 'cd4',
            '--subset_to_CD4_cells',
            '--organism', 'human',
            '--force_variable_genes', str(genes_file),
            '--batch_key', 'batch',
            '--batch_integration_method', 'harmony',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        assert result.returncode != 0
        assert 'mutually exclusive' in result.stdout + result.stderr


class TestCdSubsetPairingRule:
    """Requirement 6: cd4/cd8 AACluster_Flag values require the matching
    --subset_to_CD4_cells/--subset_to_CD8_cells flag, enforced as a hard
    sys.exit rather than Source_Branch's non-blocking warning banner.
    """

    def test_cd4_without_subset_flag_exits(self, tmp_path):
        result = _run_script([
            '--match_metaconga_aaclusters', 'cd4',
            '--organism', 'human',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert '--subset_to_CD4_cells' in combined
        assert 'ERROR' in combined

    def test_cd8_without_subset_flag_exits(self, tmp_path):
        result = _run_script([
            '--match_metaconga_aaclusters', 'cd8',
            '--organism', 'human',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert '--subset_to_CD8_cells' in combined
        assert 'ERROR' in combined

    def test_cd4_with_subset_flag_does_not_hit_this_check(self, tmp_path):
        result = _run_script([
            '--match_metaconga_aaclusters', 'cd4',
            '--subset_to_CD4_cells',
            '--organism', 'human',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert '--subset_to_CD4_cells requires' not in combined
        assert 'requires --subset_to_CD4_cells' not in combined

    def test_cd8_with_subset_flag_does_not_hit_this_check(self, tmp_path):
        result = _run_script([
            '--match_metaconga_aaclusters', 'cd8',
            '--subset_to_CD8_cells',
            '--organism', 'human',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert 'requires --subset_to_CD8_cells' not in combined

    @pytest.mark.parametrize('value', ['CD4', 'CD8'])
    def test_uppercase_value_is_lowercased_before_pairing_check(self, tmp_path, value):
        """Requirement 4.4: CD4/CD8 (uppercase) must be lowercased before
        this check runs, so passing the matching subset flag (also
        case-correct) must not trigger the pairing error."""
        subset_flag = f'--subset_to_{value.upper()}_cells'
        result = _run_script([
            '--match_metaconga_aaclusters', value,
            subset_flag,
            '--organism', 'human',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert 'requires --subset_to_CD4_cells' not in combined
        assert 'requires --subset_to_CD8_cells' not in combined


class TestMetacongaOrganismGate:
    """Requirement 7: both new flags require --organism human, enforced
    as a fail-fast sys.exit checked directly against args.organism,
    before adata is constructed."""

    def test_aaclusters_with_non_human_organism_exits(self, tmp_path):
        result = _run_script([
            '--match_metaconga_aaclusters', 'cd4',
            '--subset_to_CD4_cells',
            '--organism', 'mouse',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert '--match_metaconga_aaclusters' in combined
        assert '--organism human' in combined

    def test_clumps_with_non_human_organism_exits(self, tmp_path):
        result = _run_script([
            '--match_metaconga_clumps',
            '--organism', 'mouse',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        assert result.returncode != 0
        combined = result.stdout + result.stderr
        assert '--match_metaconga_clumps' in combined
        assert '--organism human' in combined

    def test_aaclusters_with_human_organism_does_not_hit_this_check(self, tmp_path):
        result = _run_script([
            '--match_metaconga_aaclusters', 'cd4',
            '--subset_to_CD4_cells',
            '--organism', 'human',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert 'requires --organism human' not in combined

    def test_clumps_with_human_organism_does_not_hit_this_check(self, tmp_path):
        result = _run_script([
            '--match_metaconga_clumps',
            '--organism', 'human',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert 'requires --organism human' not in combined

    def test_neither_flag_set_does_not_enforce_organism_gate(self, tmp_path):
        """Negative control: without either new flag, no organism
        restriction from this feature applies."""
        result = _run_script([
            '--organism', 'mouse',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert '--match_metaconga_aaclusters requires --organism human' not in combined
        assert '--match_metaconga_clumps requires --organism human' not in combined


class TestNoForceVariableGenesAutoInjection:
    """--match_metaconga_aaclusters must not inject
    --force_variable_genes on the user's behalf.

    The bundled gene list (hsgenes_1000_plus_cdr3aa_bias_top30_degs.tsv)
    only constrains the GEX embedding/clustering basis, not the DEG
    tests that drive aacluster matching, so it is left to the user to
    pass explicitly. These are subprocess tests with no GEX/clones data,
    so stdout is the only observable; the bundled filename is the useful
    signal, since its one and only print site was the removed injection
    warning.
    """

    def test_no_injection_message_or_bundled_filename_printed(self, tmp_path):
        result = _run_script([
            '--match_metaconga_aaclusters', 'cd4',
            '--subset_to_CD4_cells',
            '--organism', 'human',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert 'adding --force_variable_genes' not in combined
        assert 'hsgenes_1000_plus_cdr3aa_bias_top30_degs.tsv' not in combined

    def test_user_supplied_force_variable_genes_not_overridden(self, tmp_path):
        """A user-supplied --force_variable_genes value is still honored
        and never replaced by the bundled file."""
        custom_file = tmp_path / 'my_custom_genes.txt'
        custom_file.write_text('GENE1\nGENE2\n')

        result = _run_script([
            '--match_metaconga_aaclusters', 'cd4',
            '--subset_to_CD4_cells',
            '--organism', 'human',
            '--force_variable_genes', str(custom_file),
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert 'adding --force_variable_genes' not in combined
        assert 'hsgenes_1000_plus_cdr3aa_bias_top30_degs.tsv' not in combined

    def test_nothing_printed_when_aaclusters_flag_unset(self, tmp_path):
        result = _run_script([
            '--organism', 'human',
            '--outfile_prefix', str(tmp_path / 'tmp_cli_test'),
        ])
        combined = result.stdout + result.stderr
        assert 'WARNING: --match_metaconga_aaclusters' not in combined
