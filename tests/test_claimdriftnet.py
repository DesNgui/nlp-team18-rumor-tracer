"""Offline tests of claim grounding, hidden-reference isolation and weak-label pooling."""
import numpy as np
import pytest
import torch
from types import SimpleNamespace

from rumor_tracer.extract.claims import parse_claims,ground_claim,text_id,normalize_claims,validate_extraction,required_guardrails
from rumor_tracer.align.claims import factual_features
from rumor_tracer.models.claimdriftnet import ClaimDriftNet,claim_inputs
from rumor_tracer.models.claim_experiment import six_scores


def test_extraction_requires_actual_claim_list():
    assert parse_claims('```json\n{"claims":["Profit fell 8%.","Profit fell 8%."]}\n```')==["Profit fell 8%."]
    with pytest.raises(ValueError):parse_claims('{"claims":[]}')
    with pytest.raises(ValueError):parse_claims('{"claims":[1]}')
    assert parse_claims('{"claims":["Profit fell 8%."}}')==["Profit fell 8%."]


def test_source_trace_preserves_decimal_and_rejects_new_number():
    source="Revenue rose 3.8%. Profit fell 0.8%."
    evidence=ground_claim(source,"Profit fell 0.8%.")
    assert evidence["text"]=="Profit fell 0.8%."
    assert source[evidence["start"]:evidence["end"]]==evidence["text"]
    with pytest.raises(ValueError):
        ground_claim(source,"Profit fell 90%.")


def test_modal_prefix_can_only_be_reused_from_same_source_sentence():
    source="It may declare a breach, issue a fine and require changes."
    evidence=ground_claim(source,"It may issue a fine")
    assert evidence["copied_prefix"].lower()=="it may"
    assert source[evidence["start"]:evidence["end"]]=="issue a fine"
    with pytest.raises(ValueError):ground_claim(source,"It will issue a fine")
    with pytest.raises(ValueError):ground_claim("Jobs grew by 9400. Resident jobs slowed.","Resident jobs grew by 9400.")


def test_isolated_sector_names_are_rejoined_to_their_governing_claim():
    source="Jobs were in sectors such as transport, healthcare, and education."
    result=normalize_claims(source,["Jobs were in sectors","such as transport","healthcare","and education."],"a"*64)
    assert len(result)==1
    assert result[0]["text"]==source


def test_context_does_not_expose_hidden_reference_or_features():
    claim={"text":"CURRENT","parent_candidates":[{"text":"PREVIOUS"}],"root_candidates":[{"text":"ORIGINAL"}],
           "parent_features":[1,2,3,4],"root_features":[5,6,7,8]}
    child,refs,features=claim_inputs(claim,"parent")
    assert "ORIGINAL" not in refs and features==[1,2,3,4,0.,0.,0.,0.]
    assert "PREVIOUS" not in claim_inputs(claim,"root")[1]


def test_fact_features_are_text_only():
    assert factual_features("Profit fell 8% in 2026.","Profit fell 8% in 2026.")==[0,0,0,0]
    changed=factual_features("Profit will not rise 9% in 2027.","Profit may rise 8% in 2026.")
    assert changed==[1,1,1,1]


class FakeEncoder(torch.nn.Module):
    config=SimpleNamespace(hidden_size=4)
    def forward(self,input_ids,**kwargs):
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1).expand(-1,-1,4))


def test_two_heads_have_four_independent_scores():
    model=ClaimDriftNet(FakeEncoder(),True).eval()
    output=model({"input_ids":torch.ones(3,2)},torch.zeros(3,8))
    assert output.shape==(3,4)
    assert model.local_head.out_features==2 and model.original_head.out_features==2


def test_message_pooling_does_not_copy_positive_label_to_every_claim():
    logits=torch.tensor([[-2.,-3.,-4.,-5.],[2.,1.,0.,-1.]],requires_grad=True)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.amax(0),torch.ones(4))
    loss.backward()
    assert torch.count_nonzero(logits.grad[0])==0
    assert torch.count_nonzero(logits.grad[1])==4


def test_omission_is_not_silently_invented_by_four_flag_model():
    expanded=six_scores(np.zeros((2,4)))
    assert np.isnan(expanded[:,[2,5]]).all()
    assert np.isfinite(expanded[:,[0,1,3,4]]).all()


def test_source_only_completeness_rejects_lost_study_size():
    source='In a study of 1 million people, researchers identified risk factors.'
    with pytest.raises(ValueError, match='quantities missing'):
        validate_extraction(source,['researchers identified risk factors.'],'a'*64)
    claims=validate_extraction(source,[source],'a'*64)
    assert len(claims)==1


def test_condition_is_retained_with_each_consequence():
    source='If its position holds, it could rule a breach, impose a fine and require changes.'
    result=normalize_claims(source,['If its position holds, it could rule a breach','impose a fine','and require changes.'],'a'*64)
    assert [r['text'] for r in result]==[source]


def test_instruction_wrapper_is_not_a_fact():
    with pytest.raises(ValueError, match='instruction wrapper'):
        validate_extraction('Retell the following message. Jobs grew 8%.',['Retell the following message.','Jobs grew 8%.'],'a'*64)


def test_required_rules_preserve_timing_and_uncertain_benefit_missed_by_selector():
    claims=[{'claim_id':'a','text':'The company returns to public ownership.'},
            {'claim_id':'b','text':'The change begins on 31 May 2026.'},
            {'claim_id':'c','text':'The findings could lead to new treatments.'},
            {'claim_id':'d','text':'The spokesperson wore a blue tie.'}]
    assert set(required_guardrails(claims,['a']))=={'a','b','c'}


def test_broken_source_quotes_return_original_text_without_guessing_numbers_or_currency():
    source='Immune cells\ufffdthe body\ufffds defenders.'
    evidence=ground_claim(source,'Immune cells\u2014the body\u2019s defenders.')
    assert evidence['text']==source
    with pytest.raises(ValueError):ground_claim('A cost of \ufffd200 million.','A cost of $200 million.')
    with pytest.raises(ValueError):ground_claim('A rate of 0\ufffd8%.','A rate of 0.8%.')


def test_missing_detector_probabilities_do_not_silently_drop_a_core_flag():
    with pytest.raises(ValueError):six_scores(np.array([[.2,.3,np.nan,.8]]))
    with pytest.raises(ValueError):six_scores(np.ones((2,6)))


def test_modal_may_is_not_mistaken_for_a_calendar_date():
    assert factual_features('It may grow.','It might grow.')[1]==0
    assert factual_features('Jobs rose in May.','Jobs rose in June.')[1]==1


def test_source_linewrap_and_quote_spacing_do_not_break_grounding_or_condition_scope():
    source='These\n"extremophiles" survive heat.'
    assert ground_claim(source,'These"extremophiles" survive heat.')['text']==source
    source='If the claim holds, it could rule a breach,\nimpose a fine and require changes.'
    result=normalize_claims(source,['If the claim holds, it could rule a breach','impose a fine and require changes.'],'a'*64)
    assert [r['text'] for r in result]==[source]
    source='Introduced in 2024, a new plan starts in 2026.'
    assert ground_claim(source,'Introduced in 2024,a new plan starts in 2026.')['text']==source
    source='He said: "AI did not affect 82% of businesses."'
    assert ground_claim(source,'He said: "AI did not affect 82% of businesses".')['text']==source
