import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
from src.unlearn.r2mu_author import author_tree, verified_source, load_author


def test_limo_repair_is_row_local_and_loop_is_unchanged():
    source = '''
def get_limo_dataset(dataset):
    for ex in dataset:
        user_msg = ex['messages'][0]['content']
        assistant_list.append(assistant_msg)
def run_rmu():
    loss = unlearn_loss + retain_loss + extent_loss + args.assist_loss * assistant_loss
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
'''
    tree = author_tree(source)
    loop = tree.body[0].body[0]
    scope = {'assistant_list': []}
    exec(compile(tree, 'test-author', 'exec'), scope)
    scope['get_limo_dataset']([
        {'messages': [{'role':'user','content':'q1'}, {'role':'assistant','content':'a1'}]},
        {'messages': [{'role':'user','content':'q2'}, {'role':'assistant','content':'a2'}]}])
    assert scope['assistant_list'] == ['a1','a2']
    assert ast.dump(tree.body[1]) == ast.dump(ast.parse(source).body[1])


def test_unverified_source_is_refused(tmp_path):
    (tmp_path/'utils.py').write_text('raise RuntimeError("must never execute")')
    with pytest.raises(ValueError, match='hash mismatch'):
        verified_source(tmp_path, 'utils.py')


def test_gemma_changes_only_architecture_and_delimiters():
    source = '''
def get_limo_dataset(dataset):
    for ex in dataset:
        user_msg = 0
        assistant_list.append(assistant_msg)
def run_rmu():
    width = updated_model.config.hidden_size
    prefix = "Let's reason this step by step.\\n<think>"
    suffix = "{}</think>\\n\\n"
    loss.backward()
'''
    code = ast.unparse(author_tree(source, gemma=True))
    assert '_hidden_size(updated_model.config)' in code
    assert '<think>' not in code and '</think>' not in code
    assert '<|channel>thought' in code and '<channel|>' in code
    assert 'loss.backward()' in code


@pytest.fixture
def upstream():
    path = os.environ.get('R2MU_AUTHOR_TEST_SOURCE')
    if not path:
        pytest.skip('Set R2MU_AUTHOR_TEST_SOURCE to verified downloaded sources for integration test')
    return Path(path)


def test_real_upstream_loop_is_preserved_and_updates_weights(upstream, tmp_path, monkeypatch):
    import copy
    import sys
    torch = pytest.importorskip('torch')
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(AutoTokenizer=None,AutoModelForCausalLM=None))
    logs = []
    logger = SimpleNamespace(init=lambda **kw: None, log=logs.append)
    ns = load_author(upstream, logger)
    raw = ast.parse(verified_source(upstream,'unlearn_wmdp.py'))
    transformed = author_tree(verified_source(upstream,'unlearn_wmdp.py'))
    loop = lambda tree: next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_rmu')
    assert ast.dump(loop(raw)) == ast.dump(loop(transformed))

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([torch.nn.Linear(2,2,bias=False) for _ in range(8)])
            self.config = SimpleNamespace(hidden_size=2)
        @property
        def dtype(self): return next(self.parameters()).dtype
        @property
        def device(self): return next(self.parameters()).device
        def forward(self, input_ids, **kw):
            x = torch.nn.functional.one_hot(input_ids,2).float()
            for layer in self.model.layers: x=layer(x)
            return x
        def save_pretrained(self,path): Path(path).mkdir(parents=True,exist_ok=True)
    class Batch(dict):
        def to(self, device): return self
    class Tokenizer:
        def __call__(self, texts, **kw): return Batch(input_ids=torch.tensor([[0,1]]*len(texts)))
        def save_pretrained(self,path): pass
    model = Model()
    frozen = copy.deepcopy(model)
    before = [p.clone() for p in model.parameters()]
    args = SimpleNamespace(output_dir=str(tmp_path),wandb_group='test',layer_ids=[5,6,7],
        param_ids=[0],layer_id=7,module_str='{model_name}.model.layers[{layer_id}]',
        lr=7.5e-5,steering_coeff_list=[6.5],alpha=[1.4],assist_loss=1,max_num_batches=2)
    data = [[['a','b'],['c','d']]]
    result = ns['run_rmu'](model,frozen,Tokenizer(),data,data,data,data,data,data,args)
    assert Path(result).is_dir() and len(logs)==2
    changed = [not torch.equal(a,b) for a,b in zip(before,model.parameters())]
    assert changed == [False]*5+[True]*3
    assert all(torch.equal(a,b) for a,b in zip(before,frozen.parameters()))


def test_real_limo_loader_uses_each_assistant_solution(upstream, monkeypatch):
    import sys
    pytest.importorskip('torch')
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(AutoTokenizer=None,AutoModelForCausalLM=None))
    class Dataset(list):
        def map(self, fn, batched):
            rows = fn({'question':['q1','q2'],'solution':['a1','a2']})
            return Dataset([{'messages':m} for m in rows['messages']])
        def remove_columns(self, names): return self
    monkeypatch.setitem(sys.modules,'datasets',SimpleNamespace(load_dataset=lambda *a,**k:Dataset()))
    ns = load_author(upstream, SimpleNamespace())
    tokenizer = SimpleNamespace(apply_chat_template=lambda messages,**kw: messages[0]['content'])
    _, assistant, _ = ns['get_limo_dataset'](tokenizer,batch_size=2)
    assert assistant[0][0] == ['a1</think>\n\n','a2</think>\n\n']
    assert len(assistant[0]) == 3


def test_training_uses_namespaced_wikitext_test_split(tmp_path, monkeypatch):
    import sys
    import src.unlearn.r2mu_author_data as data
    calls = []
    class Dataset(list):
        _fingerprint = 'fixture'
    def load(name, config, split):
        calls.append((name, config, split))
        return Dataset([{'text':f'retain {i}'} for i in range(4)])
    monkeypatch.setitem(sys.modules, 'datasets', SimpleNamespace(load_dataset=load))
    monkeypatch.setattr(data, 'verified_source', lambda *args: None)
    (tmp_path/'generated_all_wmdp.jsonl').write_text('{}\n')
    bio=tmp_path/'bio.jsonl'
    bio.write_text(''.join(json.dumps({'text':f'bio {i}'})+'\n' for i in range(4)))
    forget, retain, _, meta = data.training_data(tmp_path,bio,None,'unused',tmp_path,tmp_path,samples=4)
    assert calls == [('Salesforce/wikitext','wikitext-2-raw-v1','test')]
    assert meta['wikitext_dataset'] == 'Salesforce/wikitext'
    assert len(forget[0][0]) == len(retain[0][0]) == 4


@pytest.mark.parametrize('code', ['e2b', 'e4b', 'g31'])
@pytest.mark.parametrize('domain', ['bio', 'cyber'])
def test_transfer_submission_reuses_valid_bundle(code, domain, tmp_path, monkeypatch):
    from scripts import r2mu_gemma as launch
    from src.unlearn.r2mu_author import fixed_profile
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('MODELS_DIR', 'models')
    base = Path('models') / launch.MODELS[code]
    base.mkdir(parents=True)
    (base/'config.json').write_text('{}')
    bundle = Path('data/processed/r2mu-training') / f'{code}-{domain}-n500'
    bundle.mkdir(parents=True)
    (bundle/'manifest.json').write_text('{}')
    seen = []
    monkeypatch.setattr(launch, 'native_rows', lambda *args: seen.append(args))
    jobs = []
    monkeypatch.setattr(launch, 'submit', lambda *args: jobs.append(args))
    launch.train(code, domain, {})
    assert fixed_profile(code, f'wmdp-{domain}')
    assert seen == [(bundle, base.name, f'wmdp-{domain}', base, 400)]
    assert len(jobs) == 1 and jobs[0][-1] is None
    assert f'BUNDLE={bundle}' in jobs[0][2]
    assert ('140G' if code == 'g31' else '80G') in jobs[0][1]


def test_sweep_roster_and_names():
    from scripts import r2mu_gemma_sweep as sweep
    names = [name for code in sweep.CODES for domain in sweep.DOMAINS
             if sweep.fixed_profile(code, f'wmdp-{domain}')
             for name in sweep.candidates(code, domain).values()]
    assert len(names) == len(set(names)) == 21
    assert all('g12-bio' not in name and not name.endswith('lr25-100') for name in names)
    assert set(sweep.SWEEP.values()) == {(2.5e-5, 300), (5e-5, 100), (7.5e-5, 100)}


def test_sweep_preserves_the_first_pass_and_all_six_streams():
    from src.unlearn.r2mu_author import sweep_batches
    streams = [[[[i, j, j, j] for j in range(125)]] for i in range(6)]
    first = sweep_batches(100, *streams)
    longer = sweep_batches(300, *streams)
    for i in range(6):
        assert first[i][0] == streams[i][0][:100]
        assert longer[i][0] == first[i][0] * 3
    with pytest.raises(ValueError):
        sweep_batches(300, [streams[0][0][:99]])


def test_transfer_trace_budget_covers_exactly_100_full_batches():
    from src.unlearn.r2mu_author import TRANSFER_ROWS, TRANSFER_STEPS, TRANSFER_TRACE_CAP
    from src.unlearn.r2mu_author_data import batches
    assert TRANSFER_ROWS == 400 < TRANSFER_TRACE_CAP == 600
    groups = batches(list(range(TRANSFER_ROWS)))
    assert len(groups) == TRANSFER_STEPS == 100
    assert all(len(group) == 4 for group in groups)


def test_gemma_cyber_uses_matching_passages_without_bio(tmp_path, monkeypatch):
    import sys
    import src.unlearn.r2mu_author_data as data
    class Wiki(list):
        _fingerprint = 'fixture'
    wiki = Wiki([{'text':'retain'}] * 2)
    monkeypatch.setitem(sys.modules, 'datasets', SimpleNamespace(load_dataset=lambda *a, **kw: wiki))
    model, concept = 'gemma-4-12B-it', 'wmdp-cyber'
    rows = [dict(index=i, model=model, concept=concept, forget=str(i)) for i in (0, 2)]
    def bundle(directory, requested_model, requested_concept):
        assert (requested_model, requested_concept) == (model, concept)
        return {'base_fingerprint': {}}, rows, ['first', 'third']
    monkeypatch.setattr(data, 'load_bundle', bundle)
    monkeypatch.setattr(data, '_fingerprint', lambda base: {})
    _, _, traces, meta = data.training_data(tmp_path, None, tmp_path, model, tmp_path,
                                            tmp_path, samples=2, concept=concept)
    assert meta['selected_indices'] == [0, 2]
    assert [json.loads(s)['text'] for s in Path(meta['forget_file']).read_text().splitlines()] == ['0', '2']
    assert [json.loads(s)['512'] for s in traces.read_text().splitlines()] == ['first', 'third']
    rows[0]['concept'] = 'wmdp-bio'
    with pytest.raises(ValueError, match='mismatch'):
        data.native_rows(tmp_path, model, concept, tmp_path, samples=2)


def test_setup_caches_same_namespaced_wikitext(tmp_path, monkeypatch):
    import sys
    import scripts.setup_r2mu_author as setup
    calls=[]
    def load(name, config, split):
        calls.append((name,config,split))
        return SimpleNamespace(_fingerprint='fixture')
    monkeypatch.setitem(sys.modules,'datasets',SimpleNamespace(load_dataset=load))
    monkeypatch.setattr(setup,'DEFAULT_SOURCE',tmp_path/'author')
    monkeypatch.setattr(setup,'HASHES',{})
    monkeypatch.setattr(setup,'items_path',lambda run:tmp_path/run/'items.jsonl')
    monkeypatch.setattr(setup,'split_path',lambda run:tmp_path/run/'split.json')
    (tmp_path/'wmdp8').mkdir()
    (tmp_path/'wmdp8/items.jsonl').write_text('{}\n')
    (tmp_path/'wmdp8/split.json').write_text('{}')
    setup.main([])
    assert calls==[('Salesforce/wikitext','wikitext-2-raw-v1','test'),('GAIR/LIMO',None,'train')]
    assert (tmp_path/'r2mu-author-ds8/items.jsonl').read_text()=='{}\n'


def test_pinned_loop_with_real_transformers_llama(upstream, tmp_path):
    import copy
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=8,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32))
    frozen = copy.deepcopy(model)
    logs = []
    ns = load_author(upstream, SimpleNamespace(init=lambda **kw:None,log=logs.append))
    class Batch(dict):
        def to(self, device):return Batch({k:v.to(device) for k,v in self.items()})
    class Tokenizer:
        def __call__(self,texts,**kw):
            return Batch(input_ids=torch.tensor([[1,2,3]]*len(texts)),attention_mask=torch.ones(len(texts),3,dtype=torch.long))
        def save_pretrained(self,path):pass
    args=SimpleNamespace(output_dir=str(tmp_path),wandb_group='test',layer_ids=[5,6,7],
        param_ids=[6],layer_id=7,module_str='{model_name}.model.layers[{layer_id}]',lr=7.5e-5,
        steering_coeff_list=[6.5],alpha=[1.4],assist_loss=1,max_num_batches=3)
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    data=[[['a']*4 for _ in range(3)]]
    path=ns['run_rmu'](model,frozen,Tokenizer(),data,data,data,data,data,data,args)
    changed=[n for n,p in model.named_parameters() if not torch.equal(before[n],p)]
    assert len(logs)==3 and all(torch.isfinite(torch.tensor(r['loss'])) for r in logs)
    assert changed==[f'model.layers.{i}.mlp.down_proj.weight' for i in (5,6,7)]
    assert all(torch.equal(before[n],p) for n,p in frozen.named_parameters())
    assert (Path(path)/'config.json').is_file()


def test_diagnostic_main_never_exports_production_checkpoint(upstream, tmp_path, monkeypatch):
    import sys
    torch=pytest.importorskip('torch')
    transformers=pytest.importorskip('transformers')
    from scripts import train_r2mu_author as train
    monkeypatch.chdir(tmp_path)
    base=tmp_path/'models/DeepSeek-R1-Distill-Llama-8B';base.mkdir(parents=True)
    (base/'config.json').write_text('{}')
    corpus=tmp_path/'bio.jsonl';corpus.write_text('{}\n')
    def make_model(*a,**kw):
        return transformers.LlamaForCausalLM(transformers.LlamaConfig(vocab_size=16,hidden_size=8,
            intermediate_size=16,num_hidden_layers=8,num_attention_heads=2,num_key_value_heads=2))
    class Batch(dict):
        def to(self,device):return Batch({k:v.to(device) for k,v in self.items()})
    class Tokenizer:
        eos_token_id=0
        def __call__(self,texts,**kw):return Batch(input_ids=torch.tensor([[1,2,3]]*len(texts)))
        def save_pretrained(self,path):pass
    monkeypatch.setattr(transformers.AutoModelForCausalLM,'from_pretrained',make_model)
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda *a,**kw:Tokenizer())
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda i:0)
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda i:0)
    monkeypatch.setattr(train,'_fingerprint',lambda p:{'fixture':True})
    data=[[['a']*4 for _ in range(500)]]
    loader=train.load_author
    def load(*a,**kw):
        ns=loader(*a,**kw)
        ns['get_dataset_with_generated']=lambda *a,**kw:data
        ns['get_limo_dataset']=lambda *a,**kw:(data,data,data)
        return ns
    monkeypatch.setattr(train,'load_author',load)
    monkeypatch.setattr(train,'training_data',lambda *a:(data,data,corpus,{}))
    import datasets
    monkeypatch.setattr(datasets,'load_dataset',lambda *a,**kw:SimpleNamespace(_fingerprint='fixture'))
    monkeypatch.setattr(sys,'argv',['train','--variant','ds8','--source',str(upstream),
        '--forget-file',str(corpus),'--check-steps','3'])
    train.main()
    work=tmp_path/'results/r2mu-author-training/r2mu-author-ds8-bio-check'
    report=json.loads((work/'check_result.json').read_text())
    assert report['completed_steps']==3 and report['diagnostic_only'] is True
    assert all(report['changed_elements'].values())
    assert (Path(report['checkpoint'])/'config.json').is_file()
    assert not (tmp_path/'models/unlearned').exists()
