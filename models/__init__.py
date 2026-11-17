"""Models selectable with model.type. A model is an nn.Module taking
(model_cfg, readout_cfg, n_targets, data_dir, device) with fit_preprocessing(train),
loader(frame, targets, batch_size, shuffle), param_groups() and
forward(batch) -> [batch, n_targets] predictions. Readout heads are in models/readouts.py.
The LightGBM baseline (models/gbm.py, model.type=lightgbm) is handled separately in finetune.py."""
from models.baselines import FeatureModel

#modify because 2 environments

MODELS = {
    'features': FeatureModel,
}

def get_model_class(model_type):
    if model_type == 'atom_jepa':
        from models.atom_jepa import AtomJEPAModel
        return AtomJEPAModel

    if model_type == 'chemeleon':
        from models.chemeleon import CheMeleonModel
        return CheMeleonModel

    return MODELS[model_type]