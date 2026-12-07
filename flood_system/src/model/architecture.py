"""
Phase 3 — Model Architecture
Attention U-Net for flood segmentation.
Fixed attention gate to correctly match spatial dimensions.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model
import yaml


# ─── Building blocks ───────────────────────────────────────────────────────────

def conv_block(x, filters: int, dropout: float = 0.1, name: str = ""):
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name=f"{name}_c1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_act1")(x)
    x = layers.Dropout(dropout, name=f"{name}_drop")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name=f"{name}_c2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.Activation("relu", name=f"{name}_act2")(x)
    return x


def attention_gate(x, gating, inter_channels: int, name: str = ""):
    """
    Soft attention gate.
    x       = skip connection  (higher spatial resolution)
    gating  = decoder signal   (lower spatial resolution, already upsampled by ConvTranspose)
    Both arrive at the SAME spatial size after ConvTranspose, so no upsampling needed here.
    """
    theta_x = layers.Conv2D(inter_channels, 1, padding="same",
                             name=f"{name}_theta")(x)
    phi_g   = layers.Conv2D(inter_channels, 1, padding="same",
                             name=f"{name}_phi")(gating)

    # They are already the same spatial size — just add
    add     = layers.Add(name=f"{name}_add")([theta_x, phi_g])
    act     = layers.Activation("relu",    name=f"{name}_relu")(add)
    psi     = layers.Conv2D(1, 1, padding="same", name=f"{name}_psi")(act)
    sigmoid = layers.Activation("sigmoid", name=f"{name}_sigmoid")(psi)
    return layers.Multiply(name=f"{name}_mul")([x, sigmoid])


# ─── Attention U-Net ───────────────────────────────────────────────────────────

def build_attention_unet(
    input_shape: tuple = (256, 256, 2),
    base_filters: int = 32,
    depth: int = 4,
    dropout: float = 0.1,
) -> Model:
    inputs = layers.Input(shape=input_shape, name="input")
    x      = inputs

    # ── Encoder ────────────────────────────────────────────────────────────────
    skip_connections = []
    for d in range(depth):
        f = base_filters * (2 ** d)
        x = conv_block(x, f, dropout=dropout, name=f"enc{d}")
        skip_connections.append(x)
        x = layers.MaxPooling2D((2, 2), name=f"pool{d}")(x)

    # ── Bottleneck ─────────────────────────────────────────────────────────────
    f_bn = base_filters * (2 ** depth)
    x    = conv_block(x, f_bn, dropout=dropout * 2, name="bottleneck")

    # ── Decoder ────────────────────────────────────────────────────────────────
    for d in reversed(range(depth)):
        f    = base_filters * (2 ** d)

        # Upsample first — now gating and skip are same spatial size
        x    = layers.Conv2DTranspose(f, 2, strides=2, padding="same",
                                      name=f"up{d}")(x)

        skip = skip_connections[d]

        # Attention gate — both x and skip are same size here
        skip = attention_gate(skip, gating=x,
                              inter_channels=max(f // 2, 1),
                              name=f"attn{d}")

        x    = layers.Concatenate(name=f"cat{d}")([x, skip])
        x    = conv_block(x, f, dropout=dropout, name=f"dec{d}")

    # ── Output ─────────────────────────────────────────────────────────────────
    outputs = layers.Conv2D(1, 1, activation="sigmoid", name="output")(x)
    return Model(inputs, outputs, name="AttentionUNet")


# ─── Factory ───────────────────────────────────────────────────────────────────

def build_model(config: dict) -> Model:
    mc    = config["model"]
    shape = tuple(mc["input_shape"])
    model = build_attention_unet(input_shape=shape, base_filters=32)
    return model


if __name__ == "__main__":
    import yaml
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    model = build_model(cfg)
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")