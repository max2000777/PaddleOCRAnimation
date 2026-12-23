"""Error analysis of the recognition model alone, on already cropped lines."""
from dataclasses import dataclass, field

import pandas as pd

MAX_DOTS = 5  # longer runs are counted together


TYPOGRAPHY = str.maketrans({'…': '...', '’': "'", '“': '"', '”': '"'})


def _normalize(text: str) -> str:
    return text.strip().translate(TYPOGRAPHY)


def edge_dots(text: str) -> tuple[int, int]:
    """Count the dots at the beginning and at the end of a text.

    A text made only of dots is counted once, as ending dots.
    """
    end = len(text) - len(text.rstrip('.'))
    start = 0 if end == len(text) else len(text) - len(text.lstrip('.'))
    return start, end


@dataclass
class RecErrorReport:
    """Result of `analyse_rec_errors`.

    Attributes:
        n (int): Number of compared lines.
        errors (pd.DataFrame): One row per wrong line (`index`, `truth`, `pred`, `only_dots`,
            `only_spaces`, `only_case`). `index` is the position in the given lists.
        dots (pd.DataFrame): Number of line edges (start or end) by real (rows) and predicted
            (columns) number of dots. Edges without any dot on both sides are not counted.
    """
    n: int
    errors: pd.DataFrame = field(repr=False)
    dots: pd.DataFrame = field(repr=False)

    def summary(self) -> pd.Series:
        """Main figures. The `only_*` rates are proportions of the wrong lines."""
        n_errors = len(self.errors)
        n_edges = int(self.dots.to_numpy().sum())
        n_edges_ok = sum(int(self.dots.iloc[i, i]) for i in range(len(self.dots)))
        rates = {
            name: self.errors[name].mean() if n_errors else 0.0
            for name in ('only_dots', 'only_spaces', 'only_case')
        }
        return pd.Series({
            'lines': self.n,
            'wrong_lines': n_errors,
            'error_rate': n_errors / self.n if self.n else 0.0,
            **rates,
            'edges_with_dots': n_edges,
            'edges_with_dots_error_rate': 1 - n_edges_ok / n_edges if n_edges else 0.0,
        }, dtype=object)


def analyse_rec_errors(truths: list[str], preds: list[str]) -> RecErrorReport:
    """Compare recognized texts to the ground truth and classify the errors.

    Typographic variants ("…" and "...", "’" and "'", curly quotes) are considered identical. Unlike `three_dots_metric`, dots added where the
    ground truth has none are counted.

    Args:
        truths (list[str]): Ground-truth texts.
        preds (list[str]): Recognized texts, in the same order.
    """
    if len(truths) != len(preds):
        raise ValueError(f'truths and preds should have the same length ({len(truths)} != {len(preds)})')

    labels = [str(i) for i in range(MAX_DOTS)] + [f'{MAX_DOTS}+']
    counts = [[0] * len(labels) for _ in labels]
    errors = []
    for i, (truth, pred) in enumerate(zip(truths, preds)):
        truth, pred = _normalize(truth), _normalize(pred)
        for n_true, n_pred in zip(edge_dots(truth), edge_dots(pred)):
            if n_true or n_pred:
                counts[min(n_true, MAX_DOTS)][min(n_pred, MAX_DOTS)] += 1
        if truth != pred:
            errors.append({
                'index': i, 'truth': truth, 'pred': pred,
                'only_dots': truth.replace('.', '') == pred.replace('.', ''),
                'only_spaces': truth.replace(' ', '') == pred.replace(' ', ''),
                'only_case': truth.lower() == pred.lower(),
            })

    return RecErrorReport(
        n=len(truths),
        errors=pd.DataFrame(errors, columns=['index', 'truth', 'pred', 'only_dots', 'only_spaces', 'only_case']),
        dots=pd.DataFrame(
            counts,
            index=pd.Index(labels, name='real'), columns=pd.Index(labels, name='predicted'),
        ),
    )
