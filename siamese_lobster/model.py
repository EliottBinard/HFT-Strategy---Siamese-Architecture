from __future__ import annotations

import torch
from torch import nn


class TemporalInception(nn.Module):
    """Paper-inspired temporal CNN block with four kernel sizes: 1, 3, 5, and 7."""

    def __init__(self, input_dim: int, branch_channels: int = 16, kernels: tuple[int, ...] = (1, 3, 5, 7)):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=input_dim,
                    out_channels=branch_channels,
                    kernel_size=kernel,
                    padding=kernel // 2,
                )
                for kernel in kernels
            ]
        )
        self.activation = nn.ReLU()
        self.output_dim = branch_channels * len(kernels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv1d expects batch x channels x time, while our input is batch x time x features.
        x = x.transpose(1, 2)
        outputs = [self.activation(branch(x)) for branch in self.branches]
        return torch.cat(outputs, dim=1).transpose(1, 2)

    def forward_with_intermediates(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """Return branch-wise activations so the notebook can inspect each kernel output."""

        transposed = x.transpose(1, 2)
        branch_outputs = [self.activation(branch(transposed)) for branch in self.branches]
        concatenated = torch.cat(branch_outputs, dim=1).transpose(1, 2)
        return {
            "input_time_major": x,
            "input_channel_major": transposed,
            "branch_outputs_channel_major": branch_outputs,
            "concatenated_time_major": concatenated,
        }


class CNNLSTMEncoder(nn.Module):
    """Shared Siamese encoder: temporal inception block followed by a 3-layer LSTM."""

    def __init__(
        self,
        input_dim: int,
        branch_channels: int = 16,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.inception = TemporalInception(input_dim=input_dim, branch_channels=branch_channels)
        self.lstm = nn.LSTM(
            input_size=self.inception.output_dim,
            hidden_size=hidden_dim,
            num_layers=3,
            batch_first=True,
            dropout=dropout,
        )
        self.output_dim = hidden_dim * 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.inception(x)
        _, (hidden, _) = self.lstm(encoded)

        # Concatenate the final hidden state from all 3 LSTM layers.
        return hidden.transpose(0, 1).reshape(x.size(0), -1)

    def forward_with_intermediates(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """Expose the inception output, the full LSTM sequence output, and hidden states."""

        inception_parts = self.inception.forward_with_intermediates(x)
        encoded = inception_parts["concatenated_time_major"]
        sequence_output, (hidden, cell) = self.lstm(encoded)
        flattened_hidden = hidden.transpose(0, 1).reshape(x.size(0), -1)
        return {
            "encoder_input": x,
            "inception": inception_parts,
            "encoded_sequence": encoded,
            "lstm_sequence_output": sequence_output,
            "lstm_hidden": hidden,
            "lstm_cell": cell,
            "flattened_hidden": flattened_hidden,
        }


class SiameseCNNLSTM(nn.Module):
    """
    Siamese CNN-LSTM for symmetric LOB modeling.

    The ask and bid halves are passed through the same encoder, then the decoder
    sees the difference f_ask - f_bid as described in the paper.
    """

    def __init__(
        self,
        total_feature_dim: int,
        branch_channels: int = 16,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        output_low: float = -1.0,
        output_high: float = 1.0,
    ) -> None:
        super().__init__()
        if total_feature_dim % 2 != 0:
            raise ValueError("The Siamese model expects an even number of features.")

        side_dim = total_feature_dim // 2
        self.total_feature_dim = total_feature_dim
        self.side_dim = side_dim
        self.branch_channels = branch_channels
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.encoder = CNNLSTMEncoder(
            input_dim=side_dim,
            branch_channels=branch_channels,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.output_low = output_low
        self.output_high = output_high

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        split = x.shape[-1] // 2
        ask_side = x[:, :, :split]
        bid_side = x[:, :, split:]

        ask_repr = self.encoder(ask_side)
        bid_repr = self.encoder(bid_side)
        logits = self.decoder(ask_repr - bid_repr)

        # The paper squashes the output to a bounded price-change range with a sigmoid.
        scaled = torch.sigmoid(logits) * (self.output_high - self.output_low) + self.output_low
        return scaled.squeeze(-1)

    def hyperparameter_summary(self) -> dict[str, float | int | list[int]]:
        """Summarize the main architecture choices in notebook-friendly form."""

        return {
            "total_feature_dim": self.total_feature_dim,
            "side_feature_dim": self.side_dim,
            "inception_kernel_sizes": [branch.kernel_size[0] for branch in self.encoder.inception.branches],
            "inception_branch_channels": self.branch_channels,
            "inception_output_dim": self.encoder.inception.output_dim,
            "lstm_hidden_dim": self.hidden_dim,
            "lstm_num_layers": self.encoder.lstm.num_layers,
            "decoder_hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "output_low": self.output_low,
            "output_high": self.output_high,
        }

    def forward_with_intermediates(self, x: torch.Tensor) -> dict[str, torch.Tensor | dict[str, torch.Tensor | list[torch.Tensor]]]:
        """Run a full forward pass and keep intermediate tensors for explanation/debugging."""

        split = x.shape[-1] // 2
        ask_side = x[:, :, :split]
        bid_side = x[:, :, split:]

        ask_parts = self.encoder.forward_with_intermediates(ask_side)
        bid_parts = self.encoder.forward_with_intermediates(bid_side)
        representation_difference = ask_parts["flattened_hidden"] - bid_parts["flattened_hidden"]
        logits = self.decoder(representation_difference)
        scaled = torch.sigmoid(logits) * (self.output_high - self.output_low) + self.output_low

        return {
            "model_input": x,
            "ask_side": ask_side,
            "bid_side": bid_side,
            "ask_encoder": ask_parts,
            "bid_encoder": bid_parts,
            "representation_difference": representation_difference,
            "decoder_logits": logits,
            "prediction": scaled.squeeze(-1),
        }
