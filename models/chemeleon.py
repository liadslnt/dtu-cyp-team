
import torch
from torch import nn

from chemprop import data, featurizers
from chemprop import nn as chemprop_nn

from models.readouts import build_readout

import numpy as np
from torch.utils.data import DataLoader
from chemprop.data.collate import collate_batch

class CheMeleonModel(nn.Module):

    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()

        self.cfg = cfg
        self.featurizer = featurizers.SimpleMoleculeMolGraphFeaturizer() #it will convert SMILES to graph

        #data containing weights and arichitecture hyperparameters of the pretrained chemeleon
        checkpoint = torch.load(cfg.checkpoint, map_location="cpu", weights_only=True)

         # build the encoder by using the chemelon's dmpnn architecture
        self.encoder = chemprop_nn.BondMessagePassing(**checkpoint["hyper_parameters"])

        #load the pretrained weights
        self.encoder.load_state_dict(checkpoint["state_dict"])

        #do the mean because we want for the whole molecule not just 1 atom
        self.aggregation = chemprop_nn.MeanAggregation()

        #transforms chemeleon's embeddings to cyp preidctions
        self.readout = build_readout(readout, self.encoder.output_dim, n_targets)

        #freeze if needed
        self.encoder.requires_grad_(not cfg.freeze_encoder)

        #cpu or gpu
        self._device = torch.device(device)
        self.to(self._device)


    @property
    def device(self):
        return self._device

    def train(self, mode=True):
        super().train(mode)
        if self.cfg.freeze_encoder:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass


    def loader(self, frame, targets, batch_size, shuffle=False):

        smiles = frame["canonical_smiles"].tolist()
        labels = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

        points = []

        for smi, y in zip(smiles, labels):
            point = data.MoleculeDatapoint.from_smi(smi, y)
            points.append(point)

        #represnets molecules as graphs
        dataset = data.MoleculeDataset(points, self.featurizer)
        
        #combine several graphs into one batch
        def collate(samples):
            batch = collate_batch(samples)
             #convert Chemprop's batch into the dictionary format expected by finetune.py
            return {"bmg": batch.bmg, "y": batch.Y}

        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=0)
        

    def param_groups(self):
        groups = [{'params': list(self.readout.parameters()),'lr': self.cfg.readout_lr}]
        if not self.cfg.freeze_encoder:
            groups.append({'params': list(self.encoder.parameters()),'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        bmg = batch["bmg"]
        bmg.to(self.device)

        atom_embeddings = self.encoder(bmg)

        molecule_embeddings = self.aggregation(atom_embeddings, bmg.batch)

        return self.readout(molecule_embeddings)
