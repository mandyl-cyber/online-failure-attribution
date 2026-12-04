import copy
import unittest

from scripts.prepare_external_swe_alert_source import normalize


class ExternalSWEAdapterTests(unittest.TestCase):
    def row(self,n=2,terminal=True):
        tr=[dict(role='system',system_prompt='Visible tool instructions',text=None),dict(role='user',text='Fix this issue')]
        for i in range(n):tr.extend([dict(role='ai',text='Private reasoning excluded\n```bash\necho '+str(i)+'\n```'),dict(role='user',text='' if i==0 else 'observed')])
        if terminal:tr.append(dict(role='ai',text='Done\n```\nsubmit\n```'))
        return dict(trajectory=tr,generated_patch='FORBIDDEN FINAL PATCH',eval_logs='FORBIDDEN FINAL VERDICT')

    def test_action_observation_pairs_not_message_count(self):
        task,steps,pending=normalize(self.row(80))
        self.assertEqual(len(steps),80)
        self.assertEqual(steps[-1]['native_index'],160)
        self.assertEqual(steps[-1]['native_observation_index'],161)
        self.assertEqual([s['step_id'] for s in steps],list(range(1,81)))

    def test_thought_and_posthoc_evaluation_are_not_inputs(self):
        task,steps,pending=normalize(self.row())
        self.assertNotIn('Private reasoning',str(steps))
        self.assertNotIn('FORBIDDEN',task+str(steps))
        self.assertIn('Visible tool instructions',task)

    def test_empty_observation_is_observed_not_missing(self):
        row=self.row();self.assertEqual(normalize(row)[1][0]['observation'],'')
        row['trajectory'][3]['text']=None
        with self.assertRaises(ValueError):normalize(row)

    def test_unobserved_submit_not_padded_and_other_pending_not_called_submit(self):
        task,steps,pending=normalize(self.row())
        self.assertEqual(len(steps),2);self.assertEqual(pending['kind'],'terminal_submit_control')
        row=self.row();row['trajectory'][-1]['text']='```\nrm important_file\n```'
        self.assertEqual(normalize(row)[2]['kind'],'unobserved_agent_action')
        self.assertIsNone(normalize(self.row(terminal=False))[2])

    def test_ambiguous_code_blocks_rejected_without_guessing(self):
        row=self.row();row['trajectory'][2]['text']='```\none\n``` and ```\ntwo\n```'
        with self.assertRaises(ValueError):normalize(row)
        row['trajectory'][2]['text']='No executable code block'
        with self.assertRaises(ValueError):normalize(row)

    def test_wrong_role_sequence_rejected(self):
        row=self.row();row['trajectory'][3]['role']='ai'
        with self.assertRaises(ValueError):normalize(row)
        row=self.row();row['trajectory'][0]['system_prompt']=None
        with self.assertRaises(ValueError):normalize(row)


if __name__=='__main__':unittest.main()
