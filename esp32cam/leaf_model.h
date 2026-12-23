// Pothos small CNN, 96x96 int8, classes ['no_leaf', 'healthy', 'sick', 'dry'] (data in leaf_model.cpp).
// Trained by tinyml/train_demo.py (small, all 11 demo photos; branch small-cnn), same model as
// server/pothos_cnn_int8.tflite. 37,860 parameters, 64,960 bytes.
#pragma once
extern const unsigned char leaf_model[];
extern const unsigned int leaf_model_len;
const float LEAF_IN_SCALE = 1.0f; const int LEAF_IN_ZERO = -128;
const float LEAF_OUT_SCALE = 0.00390625f; const int LEAF_OUT_ZERO = -128;
