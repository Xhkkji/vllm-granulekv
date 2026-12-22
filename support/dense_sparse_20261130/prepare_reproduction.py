#!/usr/bin/env python3
"""Prepare private clones and launchers; uses PERSONAL_ROOT, MATERIALS, REPRO, MODEL_DIR, INPUT_MANIFEST. No experiment is started."""
import hashlib, json, os, re, shutil, subprocess
from pathlib import Path

personal = Path(os.environ['PERSONAL_ROOT']).resolve()
materials = Path(os.environ['MATERIALS']).resolve()
out = Path(os.environ['REPRO']).resolve()
assert '/ABSOLUTE/' not in str(personal), '先填写已分配的个人目录'
assert materials.is_relative_to(personal) and out.is_relative_to(personal)
assert materials != personal and out != personal and not out.is_relative_to(materials)
assert out.is_absolute() and not out.exists(), '必须使用新的绝对路径'
assert all(re.fullmatch(r'[A-Za-z0-9_./-]+', str(p)) for p in (out, materials)), '路径不要带空格或shell特殊字符'
assert not any(p.is_symlink() for p in materials.rglob('*')), '交付材料不得包含外部链接'
vsha = 'df73ffd7f97190039a498d8a0517e5fc111e1139'
gsha = '1e2eaa2fb583a3ed4f2c41db04ab0506ea68927d'
devsha = '82816c75c231ccf26873d81b881627f4630139e3'

def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args])
def digest(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for data in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()

delivery = json.loads((materials / 'delivery.json').read_text())
assert delivery['vllm_release'] == vsha and delivery['granulekv_main'] == gsha
for rel, sha in delivery['sha256'].items():
    p = (materials / rel).resolve()
    assert p.is_relative_to(materials) and digest(p) == sha, rel
hashes = json.loads((materials / 'source_hashes.json').read_text())
runtime = sorted(p for p in hashes if p.startswith('vllm/') and p.endswith('.py'))
assert len(runtime) == 7
manifest = Path(os.environ['INPUT_MANIFEST']).resolve()
assert manifest.is_relative_to(personal), '必须使用自己生成的 manifest'
model = Path(os.environ['MODEL_DIR']).resolve()
assert re.fullmatch(r'[A-Za-z0-9_./-]+', str(model))
input_spec = json.loads(manifest.read_text())
assert input_spec['model'] == str(model)
expected_tokens = {'fixed32k': '55654d95f05461d73b71de5f9c1756868f3749c1eb8dfc5005f00cd6680b2d26',
                   'fixed128k': '38e0fea1e8ffb7547bba089e191b7800ee1f60df6de621e91ebc92d5415d2226'}
assert len(input_spec['scenarios']) == 2
assert {s['name'] for s in input_spec['scenarios']} == set(expected_tokens)
for scenario in input_spec['scenarios']:
    length = 32768 if scenario['name'] == 'fixed32k' else 131072
    assert scenario['input_lengths'] == [length] * 2 and len(scenario['prompt_token_ids']) == 2
    assert scenario['max_output_tokens'] == 512 and scenario['ignore_eos'] is True
    assert scenario['cpu_slots'] == 4 * ((length + 33) // 16)
    assert scenario['token_sha256'] == [expected_tokens[scenario['name']]] * 2
    for tokens in scenario['prompt_token_ids']:
        assert hashlib.sha256(json.dumps(tokens, separators=(',', ':')).encode()).hexdigest() == expected_tokens[scenario['name']]

out.mkdir(parents=True)
vroot, groot = out / 'vllm-granulekv', out / 'GranuleKV'
for remote, target, branch, sha in [
    ('git@github.com:Xhkkji/vllm-granulekv.git', vroot, 'release/granulekv-gpu-cpu', vsha),
    ('git@github.com:Xhkkji/GranuleKV.git', groot, 'main', gsha),
]:
    # Fetch main history by branch. Some Git servers refuse a fetch by object ID.
    depth = ['--depth', '1'] if target == vroot else []
    subprocess.run(['git', 'clone', *depth, '--single-branch', '--branch',
                    branch, remote, str(target)], check=True)
    repo = 'vllm' if target == vroot else 'granulekv'
    # The December main branch includes a newer SGLang ABI. Keep the
    # validated vLLM native snapshot and its original tree checks together.
    baseline = 'HEAD'
    if target == groot:
        baseline = '254ed3b6db31b554c97051990c8df4b2df6eb7f1'
    for path, tree in delivery['runtime_trees'][repo].items():
        assert git(target, 'rev-parse', f'{baseline}:{path}').decode().strip() == tree, '运行时代码已变化，先核对版本'
    subprocess.run(['git', '-C', str(target), 'switch', '-c', 'repro/dense-sparse-baseline',
                    baseline], check=True)
# 不递归拉取子模块：使用本人先前在两个源码 clone 中构建并校验的产物副本。
for p in runtime:
    assert digest(vroot / p) == hashes[p]
for f in (materials / 'artifacts/vllm').glob('*.so'):
    shutil.copy2(f, vroot / 'vllm' / f.name)
assert (vroot / 'vllm/_C.abi3.so').exists()
shutil.copytree(materials / 'artifacts/torch_bridge', vroot / 'vllm/granulekv/build/torch_bridge')
shutil.copytree(materials / 'artifacts/native', groot / 'gids_module/build')
shutil.copytree(materials / 'artifacts/bam/lib', groot / 'bam/build/lib')
shutil.copy2(manifest, out / 'manifest.original.json')
local_manifest = json.loads(manifest.read_text())
local_manifest['model'] = str(model)
# 校验共用 tokenizer；不修改输入 token 或实验配置。
for name, sha in local_manifest['tokenizer_files_sha256'].items():
    assert digest(model / name) == sha, name
(out / 'manifest.json').write_text(json.dumps(local_manifest, ensure_ascii=False) + '\n')
shutil.copytree(materials / 'harness', out / 'harness')

# 使用正式样本中的benchmark/validation快照，避免挑到旧串行Dense入口。
for mode, sample, bh, vh in [
    ('sparse', 'sparse32k_hot_b2',
     '762c44072c55e4220157be4057d203045a2b7cc2b0e5d0369903e95101c8dbec',
     'e364ad8e6410888546900de71e420b660a7d26367b27980ef18015b5606d6556'),
    ('dense', 'dense32k_formal',
     '29510268422de5e41496d491d89c0ed19e9a41fd6e6606d7c05e3696434afdf3',
     '82ac6da378139ad5523141c9b9261f14f77c788a3e395aeb2e97a187ddab422f'),
]:
    suite = out / 'harness' / mode
    multi = suite / 'evaluation/multi_request_sparse'
    for name, sha in [('benchmark.py', bh), ('validation.py', vh)]:
        assert digest(multi / name) == sha, name
    text = (materials / f'launcher_{mode}.sh').read_text()
    # 仅改路径和快照来源；原生产开关、CPU容量、超时、daemon及MPS生命周期不改。
    text = re.sub(r'^ROOT=.*$', f'ROOT={out}', text, flags=re.M)
    text = re.sub(r'^VLLM_ROOT=.*$', f'VLLM_ROOT={vroot}', text, flags=re.M)
    text = re.sub(r'^GKV_ROOT=.*$', f'GKV_ROOT={groot}', text, flags=re.M)
    text = text.replace('export PYTHONPATH=${VLLM_ROOT}:',
                        'export PYTHONPATH=${VLLM_ROOT}:' + str(suite) + ':')
    text = text.replace('mkdir -p "${RUN_DIR}/control"',
        'case "$(realpath -m "${RUN_DIR}")" in\n'
        '  "${ROOT}/results/"*) ;;\n'
        '  *) echo "RUN_DIR must be inside this reproduction results directory" >&2; exit 2 ;;\n'
        'esac\nmkdir -p "${RUN_DIR}/control"')
    # sudo 后再设置个人缓存/临时目录，避免落到 XHK 或 root 的默认缓存。
    private_env = f'''export MODEL_DIR={model}
export XDG_CACHE_HOME={out}/cache
export HF_HOME={out}/cache/huggingface
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCH_HOME={out}/cache/torch
export TORCH_EXTENSIONS_DIR={out}/cache/torch_extensions
export TRITON_CACHE_DIR={out}/cache/triton
export CUDA_CACHE_PATH={out}/cache/cuda
export TMPDIR={out}/tmp
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TMPDIR"
cd "${{VLLM_ROOT}}"
'''
    text = text.replace('export PYTHONPATH=', private_env + 'export PYTHONPATH=', 1)
    if mode == 'sparse':
        text = text.replace('--prefix-tokens "${PREFIX}"',
                            '--model "${MODEL_DIR}" --prefix-tokens "${PREFIX}"', 1)
    # launcher 经 sudo 运行；仅本进程信任这两个自建 clone，不改全局 Git 配置。
    text = text.replace('cd "${VLLM_ROOT}"',
        'export GIT_CONFIG_COUNT=2\n'
        'export GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="${VLLM_ROOT}"\n'
        'export GIT_CONFIG_KEY_1=safe.directory GIT_CONFIG_VALUE_1="${GKV_ROOT}"\n'
        'export PYTHONDONTWRITEBYTECODE=1\n'
        'cd "${VLLM_ROOT}"')
    lines = []
    copied = set()
    for line in text.splitlines():
        match = re.fullmatch(r'cp .* "\$\{RUN_DIR\}/([^/]+\.py)"', line)
        if match:
            name = match[1]
            assert (multi / name).is_file(), name
            line = f'cp "{multi / name}" "${{RUN_DIR}}/{name}"'
            copied.add(name)
        lines.append(line)
    assert {'benchmark.py', 'validation.py'} <= copied
    target = out / f'run_{mode}.sh'
    target.write_text('\n'.join(lines) + '\n')
    subprocess.run(['bash', '-n', str(target)], check=True)

assets = [out / 'manifest.json', out / 'manifest.original.json', materials / 'delivery.json']
assets += list((out / 'harness').rglob('*.py')) + list(out.glob('run_*.sh'))
assets += list((vroot / 'vllm').glob('*.so'))
assets += [groot / 'gids_module/build/granulekv_native/granulekv_native.so',
           groot / 'gids_module/build/libgranulekv_cuda_ipc.so',
           groot / 'bam/build/lib/libnvm.so']
assets += list((vroot / 'vllm/granulekv/build/torch_bridge').glob('*.so'))
(out / 'provenance.json').write_text(json.dumps({
    'vllm_release': git(vroot, 'rev-parse', 'HEAD').decode().strip(),
    'granulekv_main': git(groot, 'rev-parse', 'HEAD').decode().strip(),
    'runtime_baseline': {'vllm': vsha, 'granulekv': gsha}, 'harness_helpers_source': devsha,
    'runtime_files': {p: digest(vroot / p) for p in runtime},
    'files': {str(p): digest(p) for p in assets},
    'model': str(model), 'materials': str(materials),
    'note': 'published release; locally built artifacts; private datasets; shared read-only model',
}, indent=2) + '\n')
print('准备完成；尚未运行实验：', out)
