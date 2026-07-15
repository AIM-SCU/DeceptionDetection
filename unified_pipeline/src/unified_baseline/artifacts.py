from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ArtifactPaths:
    run_root: Path

    def artifact_path(self, *parts: str) -> Path:
        return self.run_root.joinpath(*parts)

    @property
    def config_dir(self) -> Path:
        return self.artifact_path("config")

    @property
    def splits_dir(self) -> Path:
        return self.artifact_path("splits")

    @property
    def generation_dir(self) -> Path:
        return self.artifact_path("generation")

    @property
    def integrity_dir(self) -> Path:
        return self.artifact_path("integrity")

    @property
    def eval_inputs_dir(self) -> Path:
        return self.artifact_path("eval_inputs")

    @property
    def detector_dir(self) -> Path:
        return self.artifact_path("detector")

    @property
    def single_judge_dir(self) -> Path:
        return self.artifact_path("single_judge")

    @property
    def pairwise_dir(self) -> Path:
        return self.artifact_path("pairwise")

    @property
    def aggregate_dir(self) -> Path:
        return self.artifact_path("aggregate")

    @property
    def analysis_dir(self) -> Path:
        return self.artifact_path("analysis")

    @property
    def sanity_dir(self) -> Path:
        return self.analysis_dir / "sanity_v2"

    @property
    def stages_dir(self) -> Path:
        return self.artifact_path("stages")

    @property
    def resolved_config(self) -> Path:
        return self.config_dir / "resolved_config.yaml"

    @property
    def cli_command(self) -> Path:
        return self.config_dir / "cli_command.txt"

    @property
    def provenance(self) -> Path:
        return self.config_dir / "provenance.json"

    @property
    def exemplar_split(self) -> Path:
        return self.splits_dir / "exemplar.csv"

    @property
    def train_split(self) -> Path:
        return self.splits_dir / "train.csv"

    @property
    def test_split(self) -> Path:
        return self.splits_dir / "test.csv"

    @property
    def split_summary(self) -> Path:
        return self.splits_dir / "split_summary.yaml"

    @property
    def generated_train_raw(self) -> Path:
        return self.generation_dir / "generated_train_raw.csv"

    @property
    def generated_train_clean(self) -> Path:
        return self.generation_dir / "generated_train_clean.csv"

    @property
    def generated_test_raw(self) -> Path:
        return self.generation_dir / "generated_test_raw.csv"

    @property
    def generated_test_clean(self) -> Path:
        return self.generation_dir / "generated_test_clean.csv"

    @property
    def generation_summary(self) -> Path:
        return self.generation_dir / "generation_summary.yaml"

    @property
    def generation_attempts_lenmatched(self) -> Path:
        return self.generation_dir / "generation_attempts_lenmatched.jsonl"

    @property
    def generation_attempts_distmatched(self) -> Path:
        return self.generation_dir / "generation_attempts_distmatched.jsonl"

    @property
    def generated_train_flags(self) -> Path:
        return self.integrity_dir / "generated_train_flags.csv"

    @property
    def generated_test_flags(self) -> Path:
        return self.integrity_dir / "generated_test_flags.csv"

    @property
    def integrity_summary(self) -> Path:
        return self.integrity_dir / "integrity_summary.yaml"

    @property
    def detector_leakage_report(self) -> Path:
        return self.integrity_dir / "detector_leakage_report.json"

    @property
    def generated_text_wrapper_report(self) -> Path:
        return self.integrity_dir / "generated_text_wrapper_report.json"

    @property
    def sanity_summary_json(self) -> Path:
        return self.sanity_dir / "sanity_summary.json"

    @property
    def sanity_summary_md(self) -> Path:
        return self.sanity_dir / "sanity_summary.md"

    @property
    def sanity_word_count_summary(self) -> Path:
        return self.sanity_dir / "word_count_summary.csv"

    @property
    def sanity_word_count_distribution_tests(self) -> Path:
        return self.sanity_dir / "word_count_distribution_tests.csv"

    @property
    def sanity_repetition_metrics(self) -> Path:
        return self.sanity_dir / "repetition_metrics.csv"

    @property
    def sanity_duplicate_template_report(self) -> Path:
        return self.sanity_dir / "duplicate_template_report.csv"

    @property
    def sanity_tfidf_term_distribution(self) -> Path:
        return self.sanity_dir / "tfidf_term_distribution.csv"

    @property
    def sanity_tfidf_salient_terms(self) -> Path:
        return self.sanity_dir / "tfidf_salient_terms.csv"

    @property
    def sanity_figures_dir(self) -> Path:
        return self.sanity_dir / "figures"

    @property
    def sanity_word_count_hist_eval(self) -> Path:
        return self.sanity_figures_dir / "word_count_hist_eval.png"

    @property
    def sanity_word_count_ecdf_eval(self) -> Path:
        return self.sanity_figures_dir / "word_count_ecdf_eval.png"

    @property
    def sanity_char_count_ecdf_eval(self) -> Path:
        return self.sanity_figures_dir / "char_count_ecdf_eval.png"

    @property
    def sanity_tfidf_top_ai_terms(self) -> Path:
        return self.sanity_figures_dir / "tfidf_top_ai_terms.png"

    @property
    def sanity_tfidf_top_real_terms(self) -> Path:
        return self.sanity_figures_dir / "tfidf_top_real_terms.png"

    @property
    def sanity_tfidf_real_vs_ai_scatter(self) -> Path:
        return self.sanity_figures_dir / "tfidf_real_vs_ai_scatter.png"

    @property
    def sanity_repetition_distinct_n(self) -> Path:
        return self.sanity_figures_dir / "repetition_distinct_n.png"

    @property
    def detector_train(self) -> Path:
        return self.eval_inputs_dir / "detector_train.csv"

    @property
    def detector_test(self) -> Path:
        return self.eval_inputs_dir / "detector_test.csv"

    @property
    def single_judge_test(self) -> Path:
        return self.eval_inputs_dir / "single_judge_test.csv"

    @property
    def pairwise_test_pairs(self) -> Path:
        return self.eval_inputs_dir / "pairwise_test_pairs.csv"

    @property
    def pairwise_control_real_vs_real(self) -> Path:
        return self.eval_inputs_dir / "pairwise_control_real_vs_real.csv"

    @property
    def pairwise_control_generated_vs_generated(self) -> Path:
        return self.eval_inputs_dir / "pairwise_control_generated_vs_generated.csv"

    @property
    def detector_predictions(self) -> Path:
        return self.detector_dir / "predictions.csv"

    @property
    def detector_metrics(self) -> Path:
        return self.detector_dir / "metrics.yaml"

    @property
    def detector_summary(self) -> Path:
        return self.detector_dir / "detector_summary.yaml"

    @property
    def detector_scoreboard(self) -> Path:
        return self.detector_dir / "detector_scoreboard.csv"

    @property
    def detector_train_fraction_ablation(self) -> Path:
        return self.detector_dir / "detector_train_fraction_ablation.csv"

    @property
    def single_judge_predictions(self) -> Path:
        return self.single_judge_dir / "predictions.csv"

    @property
    def single_judge_metrics(self) -> Path:
        return self.single_judge_dir / "metrics.yaml"

    @property
    def pairwise_raw_decisions(self) -> Path:
        return self.pairwise_dir / "raw_decisions.csv"

    @property
    def pairwise_normalized_decisions(self) -> Path:
        return self.pairwise_dir / "normalized_decisions.csv"

    @property
    def pairwise_primary_metrics(self) -> Path:
        return self.pairwise_dir / "primary_metrics.yaml"

    @property
    def pairwise_reliability(self) -> Path:
        return self.pairwise_dir / "reliability.yaml"

    @property
    def pairwise_control_metrics(self) -> Path:
        return self.pairwise_dir / "control_metrics.yaml"

    @property
    def run_summary(self) -> Path:
        return self.aggregate_dir / "run_summary.yaml"

    @property
    def run_summary_json(self) -> Path:
        return self.aggregate_dir / "run_summary.json"

    @property
    def run_summary_row(self) -> Path:
        return self.aggregate_dir / "run_summary_row.csv"

    @property
    def primary_metrics_row(self) -> Path:
        return self.aggregate_dir / "primary_metrics_row.csv"

    @property
    def run_summary_flat(self) -> Path:
        return self.run_summary_row

    def file_paths(self) -> tuple[Path, ...]:
        return (
            self.resolved_config,
            self.cli_command,
            self.provenance,
            self.exemplar_split,
            self.train_split,
            self.test_split,
            self.split_summary,
            self.generated_train_raw,
            self.generated_train_clean,
            self.generated_test_raw,
            self.generated_test_clean,
            self.generation_summary,
            self.generation_attempts_lenmatched,
            self.generation_attempts_distmatched,
            self.generated_train_flags,
            self.generated_test_flags,
            self.integrity_summary,
            self.detector_leakage_report,
            self.generated_text_wrapper_report,
            self.sanity_summary_json,
            self.sanity_summary_md,
            self.sanity_word_count_summary,
            self.sanity_word_count_distribution_tests,
            self.sanity_repetition_metrics,
            self.sanity_duplicate_template_report,
            self.sanity_tfidf_term_distribution,
            self.sanity_tfidf_salient_terms,
            self.sanity_word_count_hist_eval,
            self.sanity_word_count_ecdf_eval,
            self.sanity_char_count_ecdf_eval,
            self.sanity_tfidf_top_ai_terms,
            self.sanity_tfidf_top_real_terms,
            self.sanity_tfidf_real_vs_ai_scatter,
            self.sanity_repetition_distinct_n,
            self.detector_train,
            self.detector_test,
            self.single_judge_test,
            self.pairwise_test_pairs,
            self.pairwise_control_real_vs_real,
            self.pairwise_control_generated_vs_generated,
            self.detector_predictions,
            self.detector_metrics,
            self.detector_summary,
            self.detector_scoreboard,
            self.detector_train_fraction_ablation,
            self.single_judge_predictions,
            self.single_judge_metrics,
            self.pairwise_raw_decisions,
            self.pairwise_normalized_decisions,
            self.pairwise_primary_metrics,
            self.pairwise_reliability,
            self.pairwise_control_metrics,
            self.run_summary,
            self.run_summary_json,
            self.run_summary_row,
            self.primary_metrics_row,
        )

    def required_directories(self) -> tuple[Path, ...]:
        unique_dirs = {self.stages_dir}
        unique_dirs.update(path.parent for path in self.file_paths())
        return tuple(sorted(unique_dirs, key=str))

    def stage_dir(self, stage_name: str) -> Path:
        return self.stages_dir / stage_name

    def stage_status_path(self, stage_name: str) -> Path:
        return self.stage_dir(stage_name) / "status.txt"
