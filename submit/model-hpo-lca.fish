set exp model-hpo-lca

function submit \
    --argument-names \
        model_dim \
        muon_det_latent_len \
        muon_det_num_processors \
        decoder_num_layers

    set run D-{$model_dim}-Z-{$muon_det_latent_len}-Lproc-{$muon_det_num_processors}-Ldec-{$decoder_num_layers}

    pueue add -g gpu0 \
        uv run python scripts/train.py \
            exp={$exp} \
            run={$run} \
            model=latent_cross_attention \
            model.model_dim=$model_dim \
            model.muon_det_latent_len=$muon_det_latent_len \
            model.muon_det_num_processors=$muon_det_num_processors \
            model.decoder_num_layers=$decoder_num_layers \
            optim.max_epochs=100 \
            torch.seed=1337
end

submit 64 32 1 1
submit 64 32 1 2
submit 64 32 1 4
submit 64 32 2 1
submit 64 32 2 2
submit 64 32 2 4

submit 64 64 1 1
submit 64 64 1 2
submit 64 64 1 4
submit 64 64 2 1
submit 64 64 2 2
submit 64 64 2 4

submit 128 64 1 1
submit 128 64 1 2
submit 128 64 1 4
submit 128 64 2 1
submit 128 64 2 2
submit 128 64 2 4

submit 128 32 1 1
submit 128 32 1 2
submit 128 32 1 4
submit 128 32 2 1
submit 128 32 2 2
submit 128 32 2 4

submit 256 32 1 1
submit 256 32 1 2
submit 256 32 1 4
submit 256 32 2 1
submit 256 32 2 2
submit 256 32 2 4
