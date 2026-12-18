// MobileNetV2-0.35 96x96 int8 leaf model (data in leaf_model.cpp, made by tinyml/train_tiny.py)
#pragma once
extern const unsigned char leaf_model[];
extern const unsigned int leaf_model_len;
const float LEAF_IN_SCALE = 1.0f; const int LEAF_IN_ZERO = -128;
const float LEAF_OUT_SCALE = 0.00390625f; const int LEAF_OUT_ZERO = -128;
