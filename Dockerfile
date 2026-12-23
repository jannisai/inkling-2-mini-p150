FROM ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64@sha256:ced81fe088766cb7aab8a609c47904bc40cbdbad3624c739000c4cf801335b74
LABEL io.jannisai.inkling.weight-pack="inkling-p150-bfp4-v1"
ENV MESH_DEVICE=P150 ARCH_NAME=blackhole VLLM_PLUGINS=tt,tt_model_registry EXTRA_MODELS_DIR=/opt/inkling/bundles
COPY --chown=container_app_user:container_app_user tt/ /home/container_app_user/tt-metal/models/demos/inkling/tt/
ARG INKLING_BUILD_BAND_SDPA=1
RUN if [ "$INKLING_BUILD_BAND_SDPA" = 1 ]; then bash "$TT_METAL_HOME/models/demos/inkling/tt/kernels/band_sdpa/build.sh"; fi
# Keep the launch files readable under the image user even for umask 077 checkouts.
COPY --chown=container_app_user:container_app_user vllm_bundle/ /opt/inkling/bundles/inkling/
COPY --chown=container_app_user:container_app_user model_dir/ /opt/inkling/model/
COPY --chown=container_app_user:container_app_user release/serve.sh /opt/inkling/serve.sh
RUN test -r /opt/inkling/serve.sh && test -r /opt/inkling/model/config.json && \
    test -r /opt/inkling/bundles/inkling/vllm_metadata.json
WORKDIR /home/container_app_user/vllm-tt-plugin
# Modified upstream TT plugin. Enable the requested scheduling extension.
# Keep the base scheduler intact and check the pinned selector at build time.
RUN file=src/vllm_tt_plugin/platform.py && \
    grep -Fqx 'TT_SCHEDULER_CLS = "vllm_tt_plugin.scheduler.TTScheduler"' "$file" && \
    sed -i '/^TT_SCHEDULER_CLS = /a\# Inkling port, optional chat scheduling.\nif os.getenv("INKLING_POOL_CHAT_STEPS", "0") != "0":\n    TT_SCHEDULER_CLS = "models.demos.inkling.tt.chat_scheduler.InklingChatScheduler"\nelif os.getenv("INKLING_BUSY_PREFILL_ROWS", "0") != "0":\n    TT_SCHEDULER_CLS = "models.demos.inkling.tt.busy_scheduler.InklingScheduler"' "$file"
# Modified upstream Blackhole TT-LLK, compiled only into explicitly selected BFP4 kernels.
ARG INKLING_BUILD_BFP4_PHASE02=1
RUN if [ "$INKLING_BUILD_BFP4_PHASE02" = 1 ]; then \
    python3 "$TT_METAL_HOME/models/demos/inkling/tt/kernels/bh_phase.py" "$TT_METAL_HOME"; fi
RUN cd "$TT_METAL_HOME/models/demos/inkling/tt" && \
    c++ -std=c++17 -O3 -fPIC -shared target_cdf.cpp -o _target_cdf.so
COPY --chown=container_app_user:container_app_user release/shortlist.py /opt/inkling/shortlist.py
COPY --chown=container_app_user:container_app_user LICENSE NOTICE /opt/inkling/
COPY --chown=container_app_user:container_app_user licenses/ /opt/inkling/licenses/
ENV TT_METAL_CACHE=/tmp/inkling-tt-compile/
RUN mkdir -p "$TT_METAL_CACHE"
ENTRYPOINT ["/bin/bash","/opt/inkling/serve.sh"]
