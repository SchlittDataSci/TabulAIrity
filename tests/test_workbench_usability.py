"""Regression checks for GUI failures; no changes to core execution behavior."""
import copy
import pytest
from tabulairity.workbench import Workbench, atomic_json, check_project, read_project, validate_network


def test_preflight_reports_detached_node_and_missing_input(tmp_path):
    app=Workbench(tmp_path)
    created=app.create('Preflight')
    doc=created['project']
    doc['nets']['main']['nodes'].append({'key':'detached','fx':'pass','prompt':'recall: x','tokens':1})
    report=check_project(doc,app.project(created['id']))
    assert not report['valid']
    assert 'detached' in report['errors'][0]['message']
    doc['input']='inputs/missing.csv'
    assert len(check_project(doc,app.project(created['id']))['errors']) == 2


@pytest.mark.parametrize('edges,message',[
    ([{'source':'Start','target':'missing'}], 'missing node'),
    ([{'source':'Start','target':'output'},{'source':'Start','target':'output'}], 'Duplicate connection'),
    ([{'source':'Start','target':'output'},{'source':'output','target':'Start'}], 'cycles'),
])
def test_constructor_rejects_broken_connections(edges,message):
    graph={'nodes':[{'key':'Start'},{'key':'output'}],'edges':edges}
    with pytest.raises(ValueError,match=message): validate_network(graph)


def test_apply_constructed_cden_keeps_existing_graph(tmp_path):
    app=Workbench(tmp_path)
    created=app.create('Draft collision')
    root=app.project(created['id'])
    original=copy.deepcopy(created['project']['nets']['main'])
    draft={'name':'main','network':{'nodes':[{'key':'Start','fx':'pass','prompt':'recall: ready','tokens':1}], 'edges':[]}}
    atomic_json(root/'runs/draft/draft.json',draft)
    result=app.apply_draft(created['id'],'draft')
    assert result['applied_network']=='main_2'
    assert result['project']['nets']['main']==original
    assert result['project']['nets']['main_2']['pool']=='user'


def test_apply_rejects_missing_nested_cden_without_saving(tmp_path):
    app=Workbench(tmp_path);created=app.create('Missing child');root=app.project(created['id'])
    draft={'name':'invalid','network':{'nodes':[{'key':'Start','fx':'expandIterable','prompt':'recall: []','tokens':1,'fx_params':{'chatNet':'absent'}}],'edges':[]}}
    atomic_json(root/'runs/draft/draft.json',draft)
    with pytest.raises(ValueError,match='nested CDEN'):app.apply_draft(created['id'],'draft')
    assert 'invalid' not in read_project(root)['nets']


def test_preflight_uses_existing_nested_samples(tmp_path):
    app=Workbench(tmp_path);created=app.create('Nested');doc=created['project'];doc['entry']='nested_groups';doc['input']='inputs/groups.json';doc['output_node']='groups'
    report=check_project(doc,app.project(created['id']))
    assert report['valid'],report
    assert any('Nested inference' in x['message'] for x in report['warnings'])
