#!/usr/bin/env python3
"""Download pinned public LEval inputs and verify tokens; uses PERSONAL_ROOT, DATA_ROOT, INPUT_MANIFEST, MODEL_DIR."""
import hashlib, json, os, urllib.request
from pathlib import Path
from transformers import AutoTokenizer

personal = Path(os.environ['PERSONAL_ROOT']).resolve()
data = Path(os.environ['DATA_ROOT']).resolve()
output = Path(os.environ['INPUT_MANIFEST']).resolve()
model = Path(os.environ['MODEL_DIR']).resolve()
assert '/ABSOLUTE/' not in str(personal), '先设置自己的目录'
assert data.is_relative_to(personal) and output.is_relative_to(data)
assert not output.exists(), 'manifest 已存在，请先核对或另用一个数据目录'
version = 'cd34b050269148aed75acbbe4a599873ad0f37e9'
tokenizer_hashes = {
    'tokenizer_config.json': '5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583',
    'tokenizer.json': 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539',
}
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest()
for name, expected in tokenizer_hashes.items():
    assert sha(model / name) == expected, f'tokenizer 不符：{name}'
tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
specs = [
    ('fixed32k', 'natural_question', 11, 32768,
     '0daf58b082041c3e384d8ef990981c9e9cb5de7c49e9219ab9f8c1edb2dea568',
     '55654d95f05461d73b71de5f9c1756868f3749c1eb8dfc5005f00cd6680b2d26'),
    ('fixed128k', 'narrative_qa', 13, 131072,
     '1691f13be8c279213a9df369db29f0a2c454594a0497c0959cec64410afc0d72',
     '38e0fea1e8ffb7547bba089e191b7800ee1f60df6de621e91ebc92d5415d2226'),
]
scenarios, sources = [], []
for name, task, index, length, raw_hash, expected_tokens in specs:
    rel = f'LEval-data/Open-ended-tasks/{task}.jsonl'
    url = f'https://raw.githubusercontent.com/OpenLMLab/LEval/{version}/{rel}'
    raw = data / 'raw' / rel
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
        assert hashlib.sha256(payload).hexdigest() == raw_hash, '下载内容与固定版本不符'
        raw.write_bytes(payload)
    assert sha(raw) == raw_hash, raw
    rows = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
    context = str(rows[index]['input'])
    all_tokens = tokenizer.encode(context, add_special_tokens=False)
    assert len(all_tokens) >= length, '正文长度不足，不允许补齐或重复'
    tokens = all_tokens[:length]
    assert token_hash(tokens) == expected_tokens, f'{name} 与历史实验输入不一致'
    scenarios.append(dict(
        name=name, kind='fixed', source_dataset='leval', source_task=task,
        source_record_idx=index, source_version=version,
        source_file=rel, source_question_indices=[0, 1], questions=None, answers=None,
        slice_rule=f'first {length} context tokens; no padding or repetition',
        prompt_token_ids=[tokens, list(tokens)], token_sha256=[expected_tokens] * 2,
        input_lengths=[length] * 2, common_prefix_tokens=length, suffix_lengths=[0, 0],
        max_output_tokens=512, ignore_eos=True, cpu_slots=4 * ((length + 33) // 16),
        two_request_growth_blocks_upper_bound=2 * ((length + 512 + 15) // 16),
        max_model_len=length + 512 + 16))
    sources.append(dict(url=url, local_path=str(raw), sha256=raw_hash,
                        record_index_zero_based=index, context_sha256=hashlib.sha256(context.encode()).hexdigest()))
    print(name, 'input=', length, 'per_request_output=512', 'token_sha256=', expected_tokens)
result = dict(model=str(model), tokenizer_files_sha256=tokenizer_hashes,
              source_version=version, source_files=sources,
              paper_alignment='fixed real-document system workload; not task-quality evaluation',
              scenarios=scenarios)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, ensure_ascii=False) + '\n')
print('个人 manifest：', output, 'sha256=', sha(output))
