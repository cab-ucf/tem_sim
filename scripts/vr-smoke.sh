#!/bin/sh
# Headset mode without a headset: Monado's simulated HMD + controllers, software Vulkan, headless X.
# Needs: monado-service libopenxr-loader1 mesa-vulkan-drivers xvfb. Writes the left eye to vr_eye.ppm.
#   xvfb-run -a sh scripts/vr-smoke.sh
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json XRT_COMPOSITOR_FORCE_XCB=1 QWERTY_ENABLE=1
pkill -x monado-service; rm -f /tmp/monado_comp_ipc
(sleep 300 | monado-service > monado.log 2>&1) &
for i in $(seq 40); do [ -S /tmp/monado_comp_ipc ] && break; sleep 0.5; done
TEM_SHOT=vr_eye.ppm timeout 150 ./target/release/tem-view --vr "${1:-scenarios/03-au-hrtem.toml}"
rc=$?
pkill monado-service
exit $rc
