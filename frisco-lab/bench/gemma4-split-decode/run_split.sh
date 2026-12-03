#!/bin/sh
# Split decode attention, end to end, same binary A/B (GEMMA4_SPLIT=0 / 1), under the GPU lock with the server's model
# unloaded: decode speed against context, the gate (split on), long teacher forcing (both). Usage: run_split.sh TAG
TAG=$1
A=/c/PROJECTS/basalt/.work/gemma4/attn
PY=/c/PROJECTS/basalt/.work/gemma4/refvenv/Scripts/python.exe
PACK='C:\PROJECTS\basalt\models\Gemma-4-26B-A4B-it-NVFP4.basalt'
GGUF='C:\PROJECTS\basalt\models\src\gemma-4-26B-A4B-it-BF16.gguf'
NEW='C:\PROJECTS\basalt\.work\basalt-g4-decode\bin\basalt.exe'
export PYTHONIOENCODING=utf-8
export BASALT_CUDA_BIN='C:\PROJECTS\basalt\.work\toolchain\venv\Lib\site-packages\nvidia\cu13\bin'
python $A/lock.py gemma4-split | tail -1
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
cd /c/PROJECTS/basalt/.work/basalt-g4-decode/bench/gemma4 || exit 1
for S in 0 1; do
  GEMMA4_SPLIT=$S $PY $A/dec_bench.py "$NEW" "$PACK" "$GGUF" $A/dec-$TAG-split$S.json > $A/dec-$TAG-split$S.log 2>&1; echo "dec split=$S exit=$?"
done
for S in 0 1; do
  GEMMA4_SPLIT=$S $PY $A/tf_long.py run "$NEW" "$PACK" "$GGUF" $A/tf-$TAG-split$S.json > $A/tf-$TAG-split$S.log 2>&1; echo "tf split=$S exit=$?"
done
cd /c/PROJECTS/basalt/.work/gemma4 || exit 1
GEMMA4_SPLIT=1 $PY engine_gate.py "$NEW" "$PACK" --every 2 --gguf "$GGUF" > $A/gate-$TAG.log 2>&1; echo "gate exit=$?"
rm -rf /c/PROJECTS/basalt/.work/gpu.lock
echo released
