export CUDA_VISIBLE_DEVICES=0

model_name=iTransformer
strategy="Decouple"

# Decouple参数配置
decouple_mlp_layers_list=(1 2 3 4)
decouple_include_normalized_list=(0 1)
decouple_include_timestamp_list=(0 1)
decouple_use_ve_list=(0 1)
decouple_ve_dim_list=(256)

echo "========== Starting Decouple Tests =========="

# ===================================
# Solar数据集测试（4个预测长度）
# ===================================
echo "Testing Solar dataset..."
solar_pred_lens=(96 192 336 720)

for pred_len in "${solar_pred_lens[@]}"
do
for mlp_layers in "${decouple_mlp_layers_list[@]}"
do
for include_normalized in "${decouple_include_normalized_list[@]}"
do
for include_timestamp in "${decouple_include_timestamp_list[@]}"
do
for use_ve in "${decouple_use_ve_list[@]}"
do
for ve_dim in "${decouple_ve_dim_list[@]}"
do
echo "Solar_$pred_len: mlp=$mlp_layers, norm=$include_normalized, time=$include_timestamp, ve=$use_ve, dim=$ve_dim"
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/Solar/ \
  --data_path solar_AL.txt \
  --model_id solar_96_$pred_len \
  --model $model_name \
  --data Solar \
  --features M \
  --freq 't' \
  --d_mark 10 \
  --embed 'time2D' \
  --seq_len 96 \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 137 \
  --dec_in 137 \
  --c_out 137 \
  --des 'Exp' \
  --d_model 512 \
  --d_ff 512 \
  --learning_rate 0.0005 \
  --strategy $strategy \
  --itr 1 \
  --decouple_mlp_layers $mlp_layers \
  --decouple_include_normalized $include_normalized \
  --decouple_include_timestamp $include_timestamp \
  --decouple_use_ve $use_ve \
  --decouple_ve_dim $ve_dim
done
done
done
done
done
done


# ===================================
# Weather数据集测试（4个预测长度）
# ===================================
echo "Testing Weather dataset..."
weather_pred_lens=(96 192 336 720)

for pred_len in "${weather_pred_lens[@]}"
do
for mlp_layers in "${decouple_mlp_layers_list[@]}"
do
for include_normalized in "${decouple_include_normalized_list[@]}"
do
for include_timestamp in "${decouple_include_timestamp_list[@]}"
do
for use_ve in "${decouple_use_ve_list[@]}"
do
for ve_dim in "${decouple_ve_dim_list[@]}"
do
echo "Weather_$pred_len: mlp=$mlp_layers, norm=$include_normalized, time=$include_timestamp, ve=$use_ve, dim=$ve_dim"
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_96_$pred_len \
  --model $model_name \
  --data custom \
  --features M \
  --freq 't' \
  --d_mark 10 \
  --embed 'time2D' \
  --seq_len 96 \
  --pred_len $pred_len \
  --e_layers 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --d_model 512 \
  --d_ff 512 \
  --strategy $strategy \
  --itr 1 \
  --decouple_mlp_layers $mlp_layers \
  --decouple_include_normalized $include_normalized \
  --decouple_include_timestamp $include_timestamp \
  --decouple_use_ve $use_ve \
  --decouple_ve_dim $ve_dim
done
done
done
done
done
done

echo "========== All Decouple Tests Completed =========="







# export CUDA_VISIBLE_DEVICES=0

# model_name=iTransformer
strategys=("RevIN_no_affine" "RevIN_with_affine" "RevIN_mean_only" "SIN")

echo "========== Starting Strategy Tests =========="

# ===================================
# Solar数据集测试（4个预测长度 × 4个策略）
# ===================================
echo "Testing Solar dataset with multiple strategies..."
solar_pred_lens=(96 192 336 720)

for pred_len in "${solar_pred_lens[@]}"
do
for strategy in "${strategys[@]}"
do
echo "Solar_$pred_len with strategy: $strategy"
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/Solar/ \
  --data_path solar_AL.txt \
  --model_id solar_96_$pred_len \
  --model $model_name \
  --data Solar \
  --features M \
  --seq_len 96 \
  --pred_len $pred_len \
  --e_layers 2 \
  --enc_in 137 \
  --dec_in 137 \
  --c_out 137 \
  --des 'Exp' \
  --d_model 512 \
  --d_ff 512 \
  --learning_rate 0.0005 \
  --strategy $strategy \
  --itr 1
done
done

# ===================================
# Weather数据集测试（4个预测长度 × 4个策略）
# ===================================
echo "Testing Weather dataset with multiple strategies..."
weather_pred_lens=(96 192 336 720)

for pred_len in "${weather_pred_lens[@]}"
do
for strategy in "${strategys[@]}"
do
echo "Weather_$pred_len with strategy: $strategy"
python -u run.py \
  --is_training 1 \
  --root_path ./dataset/weather/ \
  --data_path weather.csv \
  --model_id weather_96_$pred_len \
  --model $model_name \
  --data custom \
  --features M \
  --seq_len 96 \
  --pred_len $pred_len \
  --e_layers 3 \
  --enc_in 21 \
  --dec_in 21 \
  --c_out 21 \
  --des 'Exp' \
  --d_model 512 \
  --d_ff 512 \
  --strategy $strategy \
  --itr 1
done
done




echo "========== All Strategy Tests Completed =========="