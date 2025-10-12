export CUDA_VISIBLE_DEVICES=0

is_training=1

model_name=iTransformer
strategys=("RevIN_no_affine" "RevIN_with_affine" "RevIN_mean_only" "SIN")
# strategys=("RevIN_no_affine")
# strategys=("SIN")


echo "========== Starting RevIN Strategies Tests =========="

# ===================================
# Solar数据集测试（4个预测长度 × 4个策略）
# ===================================
echo "Testing Solar dataset with multiple strategies..."
# solar_pred_lens=(96 192 336 720)
solar_pred_lens=(720)

for pred_len in "${solar_pred_lens[@]}"
do
for strategy in "${strategys[@]}"
do
echo "Solar_$pred_len with strategy: $strategy"
python -u run.py \
  --is_training $is_training  \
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
# weather_pred_lens=(96 192 336 720)
weather_pred_lens=(720)

for pred_len in "${weather_pred_lens[@]}"
do
for strategy in "${strategys[@]}"
do
echo "Weather_$pred_len with strategy: $strategy"
python -u run.py \
  --is_training $is_training  \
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

echo "========== All RevIN Strategy Tests Completed =========="














model_name=iTransformer
strategy="Decouple"

# Decouple参数配置
echo "========== Starting Decouple Tests =========="

# 共用的预测长度设置，weather和solar一起跑
# pred_lens=(96 192 336 720)
pred_lens=(720)

# ===================================
# Solar数据集测试（最佳配置）
# ===================================
echo "Testing Solar dataset with best configurations..."

for pred_len in "${pred_lens[@]}"
do
    # 根据预测长度设置Solar最佳配置参数
    case $pred_len in
        96)
            mlp_layers=3
            include_normalized=1
            include_timestamp=0
            use_ve=1
            ;;
        192)
            mlp_layers=1
            include_normalized=0
            include_timestamp=1
            use_ve=1
            ;;
        336)
            mlp_layers=1
            include_normalized=0
            include_timestamp=1
            use_ve=1
            ;;
        720)
            mlp_layers=3
            include_normalized=0
            include_timestamp=1
            use_ve=1
            ;;
    esac
    
    ve_dim=256
    echo "Solar_$pred_len BEST: mlp=$mlp_layers, norm=$include_normalized, time=$include_timestamp, ve=$use_ve, dim=$ve_dim"
    
    python -u run.py \
      --is_training $is_training  \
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


# ===================================
# Weather数据集测试（最佳配置）
# ===================================
echo "Testing Weather dataset with best configurations..."

for pred_len in "${pred_lens[@]}"
do
    # 根据预测长度设置Weather最佳配置参数
    case $pred_len in
        96)
            mlp_layers=4
            include_normalized=1
            include_timestamp=1
            use_ve=1
            ;;
        192)
            mlp_layers=3
            include_normalized=1
            include_timestamp=1
            use_ve=1
            ;;
        336)
            mlp_layers=4
            include_normalized=1
            include_timestamp=0
            use_ve=1
            ;;
        720)
            mlp_layers=4
            include_normalized=1
            include_timestamp=1
            use_ve=1
            ;;
    esac
    
    ve_dim=256
    echo "Weather_$pred_len BEST: mlp=$mlp_layers, norm=$include_normalized, time=$include_timestamp, ve=$use_ve, dim=$ve_dim"
    
    python -u run.py \
      --is_training $is_training  \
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

echo "========== All Decouple Tests Completed =========="





