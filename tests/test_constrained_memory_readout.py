import json
import unittest

from segmenter.constrained_memory_readout import SourceChoiceGrammar
from segmenter.phase1_7b_constrained import gate_status
from segmenter.phase1_7b_followup import decode


class Tokenizer:
    eos_token_id=1000
    def encode(self,text,add_special_tokens=False):return [ord(c) for c in text]
    def decode(self,tokens,skip_special_tokens=False):return ''.join(chr(t) for t in tokens)


class GrammarTests(unittest.TestCase):
    def test_all_reachable_leaves_are_complete_valid_choices_without_current_ids(self):
        q={'evidence_records':{'STEP_001':'a','STEP_009':'b','STEP_010':'c'}}
        grammar=SourceChoiceGrammar(Tokenizer(),q['evidence_records'])
        # 3 determinate labels * 7 nonempty subsets, plus UNKNOWN.
        self.assertEqual(len(grammar.candidates),22)
        for sequence,raw in grammar.candidates.items():
            for i,token in enumerate(sequence):self.assertIn(token,grammar.allowed(sequence[:i]))
            self.assertEqual(grammar.finish(sequence),raw)
            answer=decode(raw,q)
            self.assertTrue(answer['exact_requested_schema'])
            self.assertEqual(answer['steps'],sorted(set(answer['steps'])))
            self.assertNotIn(11,answer['steps'])
        with self.assertRaises(ValueError):grammar.finish([ord('{')])

    def test_wrong_semantics_are_permitted_not_selected_using_references(self):
        grammar=SourceChoiceGrammar(Tokenizer(),{'STEP_001':'test failed'})
        values=[json.loads(raw) for raw in grammar.candidates.values()]
        for label in ('SUPPORTED','CONTRADICTED','NOT_ESTABLISHED'):
            self.assertIn(dict(answer=label,steps=[1]),values)
        self.assertIn(dict(answer='UNKNOWN',steps=[]),values)

    def test_three_source_cap_and_unknown_when_no_history(self):
        grammar=SourceChoiceGrammar(Tokenizer(),{f'STEP_{i:03d}':'source' for i in range(1,5)})
        self.assertTrue(all(len(json.loads(raw)['steps'])<=3 for raw in grammar.candidates.values()))
        empty=SourceChoiceGrammar(Tokenizer(),{})
        self.assertEqual(list(empty.candidates.values()),['{"answer":"UNKNOWN","steps":[]}'])
        with self.assertRaises(ValueError):SourceChoiceGrammar(Tokenizer(),{f'STEP_{i:03d}':'x' for i in range(13)})

    def test_invalid_prefix_truncation_and_unquoted_answer_cannot_be_repaired(self):
        grammar=SourceChoiceGrammar(Tokenizer(),{'STEP_001':'x'})
        for raw in ('garbage','{"answer":SUPPORTED,"steps":[1]}','{"answer":"SUPPORTED","steps":[2]}'):
            with self.assertRaises(ValueError):grammar.finish(Tokenizer().encode(raw)+[1000])
        with self.assertRaises(ValueError):grammar.allowed([0])

    def test_non_roundtripping_tokenizer_is_blocked(self):
        class Broken(Tokenizer):
            def decode(self,*args,**kwargs):return 'changed'
        with self.assertRaises(ValueError):SourceChoiceGrammar(Broken(),{})

    def test_smoke_gate_requires_every_prompt_but_not_correct_answers(self):
        qq=[dict(key=str(i),prompt_sha256=str(i),evidence_records={'STEP_001':'failed'}) for i in range(8)]
        rows=[dict(key=str(i),prompt_sha256=str(i),raw='{"answer":"SUPPORTED","steps":[1]}',
                   grammar_verified=True,usage=dict(finish_reason='stop')) for i in range(8)]
        p=dict(smoke_keys=[q['key'] for q in qq])
        self.assertTrue(gate_status(qq,rows,p)['passed'])
        self.assertFalse(gate_status(qq,rows[:-1],p)['passed'])
        rows[0]['usage']['finish_reason']='length'
        self.assertFalse(gate_status(qq,rows,p)['passed'])


if __name__=='__main__':unittest.main()
