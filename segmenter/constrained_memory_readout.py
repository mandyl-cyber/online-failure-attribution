"""Finite, reference-free JSON language for this small source-selection task."""
import itertools
import json

from segmenter.phase1_7b_followup import LABELS


class SourceChoiceGrammar:
    def __init__(self, tokenizer, evidence_records):
        self.eos = tokenizer.eos_token_id
        if type(self.eos) != int:
            raise ValueError('Tokenizer must provide one explicit EOS token')
        numbers = sorted(int(key.removeprefix('STEP_')) for key in evidence_records)
        if len(numbers) > 12:
            raise ValueError('Finite grammar capped at 12 sources; do not silently prune')
        self.root = {}
        self.candidates = {}
        for answer in LABELS:
            subsets = [()] if answer == 'UNKNOWN' else itertools.chain.from_iterable(
                itertools.combinations(numbers, size) for size in range(1, min(3, len(numbers)) + 1))
            for steps in subsets:
                raw = json.dumps(dict(answer=answer, steps=list(steps)), separators=(',', ':'))
                tokens = tokenizer.encode(raw, add_special_tokens=False)
                if not tokens or self.eos in tokens or tokenizer.decode(tokens, skip_special_tokens=False) != raw:
                    raise ValueError('Tokenizer does not round-trip the constrained JSON language')
                sequence = tuple(tokens + [self.eos])
                if sequence in self.candidates:
                    raise ValueError('Tokenizer maps different choices to one sequence')
                self.candidates[sequence] = raw
                node = self.root
                for token in sequence:
                    node = node.setdefault(token, {})
        self.max_tokens = max(map(len, self.candidates))

    def allowed(self, generated):
        node = self.root
        for token in generated:
            if int(token) not in node:
                raise ValueError('Generation left the finite JSON language')
            node = node[int(token)]
        if not node:
            raise ValueError('Generation continued after EOS')
        return list(node)

    def callback(self, prompt_length):
        return lambda batch_id, ids: self.allowed(ids[prompt_length:].tolist())

    def finish(self, tokens):
        sequence = tuple(int(token) for token in tokens)
        if sequence not in self.candidates:
            raise ValueError('Incomplete or out-of-language generation; never repair')
        return self.candidates[sequence]
