from dataclasses import replace

from django.core.management.base import BaseCommand, CommandError

from rag.pipeline.config import RETRIEVAL_MODES, get_settings
from rag.pipeline.evaluation import EvaluationError, run_eval


def _fmt(value, percent=True):
    if value is None:
        return '-'
    return f'{value * 100:.1f}%' if percent else f'{value:.1f}'


class Command(BaseCommand):
    help = 'Evaluate retrieval (and optionally generation) on held-out SQuAD dev questions.'

    def add_arguments(self, parser):
        parser.add_argument('--n', type=int, default=300, help='Questions to sample.')
        parser.add_argument('--k', type=int, default=5)
        parser.add_argument('--modes', default='hybrid_rerank', help=f'Comma list of {", ".join(RETRIEVAL_MODES)}.')
        parser.add_argument('--generate', type=int, default=0,
                            help='Also generate answers with Groq for the first N questions (EM/F1).')
        parser.add_argument('--seed', type=int, default=13)
        parser.add_argument('--candidates', type=int, help='Candidates fetched (and reranked); default RAG_CANDIDATES.')
        parser.add_argument('--embedding-model', help='Evaluate a collection built with another model.')

    def handle(self, *args, **options):
        config = get_settings()
        if options['embedding_model']:
            config = replace(config, embedding_model=options['embedding_model'])
        modes = [m.strip() for m in options['modes'].split(',') if m.strip()]
        if unknown := set(modes) - set(RETRIEVAL_MODES):
            raise CommandError(f'Unknown modes: {", ".join(sorted(unknown))}')
        for mode in modes:
            self.stdout.write(f'== {mode} | {config.embedding_model} | n={options["n"]} k={options["k"]} '
                              f'candidates={options["candidates"] or config.candidates}')

            def progress(done, total, row):
                if done % 25 == 0 or done == total:
                    self.stdout.write(f'  {done}/{total}', ending='\r')
                    self.stdout.flush()

            try:
                run = run_eval(n=options['n'], k=options['k'], mode=mode, generate_n=options['generate'],
                               seed=options['seed'], candidates=options['candidates'], config=config,
                               progress=progress)
            except EvaluationError as exc:
                raise CommandError(str(exc)) from exc
            m, lat = run.metrics, run.latency
            self.stdout.write('')
            self.stdout.write(self.style.SUCCESS(
                f"  run #{run.pk}: recall@1={_fmt(m['recall_at_1'])} recall@{run.top_k}={_fmt(m['recall_at_k'])} "
                f"recall@10={_fmt(m['recall_at_10'])} precision@{run.top_k}={_fmt(m['precision_at_k'])} "
                f"MRR={_fmt(m['mrr'])} nDCG={_fmt(m['ndcg_at_k'])}"
            ))
            self.stdout.write(
                f"  retrieval latency p50={_fmt(lat['retrieval']['p50'], False)}ms "
                f"p95={_fmt(lat['retrieval']['p95'], False)}ms"
            )
            if run.generated:
                self.stdout.write(
                    f"  answers ({run.generated}): EM={_fmt(m['exact_match'])} F1={_fmt(m['f1'])} "
                    f"contains={_fmt(m['answer_contains'])} generate p50={_fmt(lat['generate']['p50'], False)}ms"
                )
            if run.error:
                self.stdout.write(self.style.WARNING(f'  {run.error}'))
