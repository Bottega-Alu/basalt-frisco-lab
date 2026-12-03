#!/bin/sh
# Gemma 4 26B-A4B, ours vs upstream (main 0d6524cd + jesdga/Gemma-4-Basalt NVFP4-F8), one GPU window:
# qwen-abliterated unloaded, the GPU lock, the same harness for every engine. Then qwen-abliterated back.
A=/c/PROJECTS/basalt/.work/gemma4/upstream-cmp
G=/c/PROJECTS/basalt/.work/gemma4
PY=$G/refvenv/Scripts/python.exe
OURS_EXE='C:\PROJECTS\basalt\bin\basalt.exe'
OURS_PACK='C:\PROJECTS\basalt\models\Gemma-4-26B-A4B-it-NVFP4.basalt'
UP_EXE='C:\PROJECTS\basalt\.work\basalt-src\bin\basalt.exe'
UP_PACK='C:\PROJECTS\basalt\models\upstream-gemma4\Gemma-4-26B-A4B-it-NVFP4-F8.basalt'
export PYTHONIOENCODING=utf-8
export BASALT_CUDA_BIN='C:\PROJECTS\basalt\.work\toolchain\venv\Lib\site-packages\nvidia\cu13\bin'
python $G/attn/lock.py gemma4-upstream-cmp | tail -1
python $A/server.py unload qwen-abliterated
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
run() { n=$1; shift; "$@" > $A/$n.log 2>&1; echo "$n exit=$?"; }
run dec-ours       $PY $A/dec_cmp.py ours       "$OURS_EXE" "$OURS_PACK" $A/dec-ours.json
run dec-up-spec    $PY $A/dec_cmp.py up-spec    "$UP_EXE"   "$UP_PACK"   $A/dec-up-spec.json
run dec-up-nospec  $PY $A/dec_cmp.py up-nospec  "$UP_EXE"   "$UP_PACK"   $A/dec-up-nospec.json -- --spec 0
run dec-up-fp8     $PY $A/dec_cmp.py up-fp8     "$UP_EXE"   "$UP_PACK"   $A/dec-up-fp8.json    -- --kv fp8
cd $G || exit 1
run gate-ours      $PY engine_gate.py "$OURS_EXE" "$OURS_PACK" --every 2
cp $G/engine-gate.err $A/gate-ours.err
run gate-up        $PY engine_gate.py "$UP_EXE"   "$UP_PACK"   --every 2
cp $G/engine-gate.err $A/gate-up.err
rm -rf /c/PROJECTS/basalt/.work/gpu.lock
echo released
python $A/server.py load qwen-abliterated
