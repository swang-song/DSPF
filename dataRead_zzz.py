import pandas as pd
import re
import os

def parse_result_file(file_path):
    """
    解析结果文件，提取模型配置和性能指标
    """
    results = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # 跳过空行
        if not line:
            i += 1
            continue
            
        # 检查是否是模型配置行（包含下划线且不包含mse/mae）
        if '_' in line and 'mse:' not in line and 'mae:' not in line:
            model_name = line
            
            # 读取下一行获取MSE和MAE
            if i + 1 < len(lines):
                next_line = lines[i + 1].strip()
                if 'mse:' in next_line and 'mae:' in next_line:
                    # 解析MSE和MAE
                    mse_match = re.search(r'mse:([\d.]+)', next_line)
                    mae_match = re.search(r'mae:([\d.]+)', next_line)
                    
                    if mse_match and mae_match:
                        mse = float(mse_match.group(1))
                        mae = float(mae_match.group(1))
                        
                        # 解析模型名称
                        parsed_config = parse_model_name(model_name)
                        parsed_config['MSE'] = mse
                        parsed_config['MAE'] = mae
                        parsed_config['Model_Name'] = model_name
                        
                        results.append(parsed_config)
                    
                    i += 2  # 跳过已处理的两行
                else:
                    i += 1
            else:
                i += 1
        else:
            i += 1
    
    return results

def parse_model_name(model_name):
    """
    解析模型名称，提取各个配置参数
    格式: 
    - Decouple: {dataset}_{seq_len}_{pred_len}_Decouple_mlp{version}_norm{flag}_time{flag}_ve{flag}_dim{size}_{seed}[_{embed}]
    - 其他策略: {dataset}_{seq_len}_{pred_len}_{strategy}[_{embed}]_{seed}
    """
    parts = model_name.split('_')
    
    config = {}
    
    try:
        # 数据集名称（第一部分）
        config['Dataset'] = parts[0]
        
        # 序列长度
        config['Seq_Length'] = int(parts[1])
        
        # 预测长度
        config['Pred_Length'] = int(parts[2])
        
        # 模型类型判断和解析
        if parts[3] == 'Decouple':
            # Decouple策略的解析
            config['Model_Type'] = 'Decouple'
            
            # MLP版本
            mlp_match = re.search(r'mlp(\d+)', parts[4])
            config['MLP_Version'] = int(mlp_match.group(1)) if mlp_match else None
            
            # Norm标志
            norm_match = re.search(r'norm(\d+)', parts[5])
            config['Norm_Flag'] = int(norm_match.group(1)) if norm_match else None
            
            # Time标志
            time_match = re.search(r'time(\d+)', parts[6])
            config['Time_Flag'] = int(time_match.group(1)) if time_match else None
            
            # VE标志
            ve_match = re.search(r've(\d+)', parts[7])
            config['VE_Flag'] = int(ve_match.group(1)) if ve_match else None
            
            # 维度
            dim_match = re.search(r'dim(\d+)', parts[8])
            config['Dimension'] = int(dim_match.group(1)) if dim_match else None
            
            # 种子
            config['Seed'] = int(parts[9]) if len(parts) > 9 and parts[9].isdigit() else 0
            
            # 检查是否有embed信息（Decouple策略的embed可能在最后）
            embed_info = None
            if len(parts) > 10:
                # 如果有第11个部分且包含字母，那就是embed
                if re.search(r'[a-zA-Z]', parts[10]):
                    embed_info = parts[10]
            config['Embed'] = embed_info
            
            # 生成两种model_id
            config['Base_Model_ID'] = f"{config['Dataset']}_{config['Seq_Length']}_{config['Pred_Length']}"
            config['Model_ID'] = f"{config['Dataset']}_{config['Seq_Length']}_{config['Pred_Length']}_mlp{config['MLP_Version']}"
            
        else:
            # 其他策略的解析（RevIN_no_affine, RevIN_with_affine, RevIN_mean_only, SIN等）
            
            # 找到最后一个数字部分作为seed
            seed_idx = -1
            for i in range(len(parts)-1, -1, -1):
                if parts[i].isdigit():
                    seed_idx = i
                    break
            
            config['Seed'] = int(parts[seed_idx]) if seed_idx != -1 else 0
            
            # 检查是否有time2D embed信息
            embed_info = None
            if 'time2D' in parts:
                embed_info = 'time2D'
                # 移除time2D部分来获取策略名称
                strategy_parts = [p for p in parts[3:seed_idx] if p != 'time2D']
            else:
                # 没有embed，策略名称是从第4部分到seed之前的所有部分
                strategy_parts = parts[3:seed_idx] if seed_idx != -1 else parts[3:]
            
            config['Embed'] = embed_info
            config['Model_Type'] = '_'.join(strategy_parts)
            
            # 其他字段设为None或默认值
            config['MLP_Version'] = None
            config['Norm_Flag'] = None
            config['Time_Flag'] = None
            config['VE_Flag'] = None
            config['Dimension'] = None
            
            # 生成model_id（其他策略基于策略名称）
            config['Base_Model_ID'] = f"{config['Dataset']}_{config['Seq_Length']}_{config['Pred_Length']}"
            config['Model_ID'] = f"{config['Dataset']}_{config['Seq_Length']}_{config['Pred_Length']}_{config['Model_Type']}"
            
    except (IndexError, ValueError) as e:
        print(f"解析模型名称时出错: {model_name}, 错误: {e}")
        # 设置默认值
        for key in ['Dataset', 'Model_Type']:
            if key not in config:
                config[key] = 'Unknown'
        for key in ['Seq_Length', 'Pred_Length', 'MLP_Version', 'Norm_Flag', 'Time_Flag', 'VE_Flag', 'Dimension', 'Seed']:
            if key not in config:
                config[key] = 0
        config['Embed'] = None
        config['Base_Model_ID'] = 'Unknown'
        config['Model_ID'] = 'Unknown'
    
    return config
    
def add_best_filters(results):
    """
    添加两种最佳配置标记：
    1. Best_Overall: 基于Strategy_Model_ID（含策略类型+embed，不含MLP版本）的最佳配置
    2. Best_MLP: 基于Model_ID（含策略类型+embed+MLP版本）的最佳配置
    """
    df = pd.DataFrame(results)
    
    # 生成包含策略和embed的model_id
    # 先生成基础的Strategy_Model_ID和Model_ID
    df['Strategy_Model_ID'] = df['Dataset'] + '_' + df['Seq_Length'].astype(str) + '_' + df['Pred_Length'].astype(str) + '_' + df['Model_Type']
    
    # 生成Model_ID（区分Decouple和其他策略）
    decouple_mask = df['Model_Type'] == 'Decouple'
    df.loc[decouple_mask, 'Model_ID'] = df.loc[decouple_mask, 'Strategy_Model_ID'] + '_mlp' + df.loc[decouple_mask, 'MLP_Version'].astype(str)
    df.loc[~decouple_mask, 'Model_ID'] = df.loc[~decouple_mask, 'Strategy_Model_ID']
    
    # 为有embed的记录添加embed信息
    embed_mask = df['Embed'].notna()
    if embed_mask.any():
        embed_suffix = '_' + df.loc[embed_mask, 'Embed'].astype(str)
        df.loc[embed_mask, 'Strategy_Model_ID'] = df.loc[embed_mask, 'Strategy_Model_ID'] + embed_suffix
        df.loc[embed_mask, 'Model_ID'] = df.loc[embed_mask, 'Model_ID'] + embed_suffix
    
    # 初始化Best列
    df['Best_Overall'] = None  # 策略内最佳（不考虑MLP版本）
    df['Best_MLP'] = None      # MLP版本内最佳
    
    # 1. 按Strategy_Model_ID分组，找到每组中MSE最小的记录（策略内最佳）
    for strategy_model_id in df['Strategy_Model_ID'].unique():
        group_mask = df['Strategy_Model_ID'] == strategy_model_id
        group_data = df[group_mask]
        
        # 找到该组中MSE最小的索引
        min_mse_idx = group_data['MSE'].idxmin()
        
        # 将最佳记录的Best_Overall列设为1
        df.loc[min_mse_idx, 'Best_Overall'] = 1
    
    # 2. 按Model_ID分组，找到每组中MSE最小的记录（MLP版本内最佳）
    for model_id in df['Model_ID'].unique():
        group_mask = df['Model_ID'] == model_id
        group_data = df[group_mask]
        
        # 找到该组中MSE最小的索引
        min_mse_idx = group_data['MSE'].idxmin()
        
        # 将最佳记录的Best_MLP列设为1
        df.loc[min_mse_idx, 'Best_MLP'] = 1
    
    return df.to_dict('records')

def save_to_excel(results, output_file):
    """
    将结果保存到Excel文件
    """
    df = pd.DataFrame(results)
    
    # 重新排列列的顺序，添加Embed列和Strategy_Model_ID列
    columns_order = [
        'Model_Name', 'Dataset', 'Seq_Length', 'Pred_Length', 'Model_Type', 
        'Best_Overall', 'Best_MLP', 'MLP_Version', 'Norm_Flag', 'Time_Flag', 
        'VE_Flag', 'Dimension', 'Embed', 'Seed', 'MSE', 'MAE', 'Base_Model_ID', 'Model_ID', 'Strategy_Model_ID'
    ]
    
    # 确保所有列都存在
    for col in columns_order:
        if col not in df.columns:
            df[col] = None
    
    df = df[columns_order]
    
    # 保存到Excel
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Results', index=False)
        
        # 获取工作表
        worksheet = writer.sheets['Results']
        
        # 自动调整列宽
        for column in worksheet.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = min(max_length + 2, 50)
            worksheet.column_dimensions[column_letter].width = adjusted_width
    
    print(f"结果已保存到: {output_file}")
    print(f"共处理了 {len(results)} 条记录")
    
    # 显示一些统计信息
    print("\n数据集统计:")
    print(df['Dataset'].value_counts())
    print("\nMLP版本统计:")
    print(df['MLP_Version'].value_counts())
    print("\n预测长度统计:")
    print(df['Pred_Length'].value_counts())
    print("\nEmbed类型统计:")
    print(df['Embed'].value_counts(dropna=False))
    print("\n最佳配置统计:")
    overall_best_count = df['Best_Overall'].value_counts()
    mlp_best_count = df['Best_MLP'].value_counts()
    print(f"总体最佳配置数量 (Best_Overall): {overall_best_count.get(1, 0)}")
    print(f"MLP版本内最佳配置数量 (Best_MLP): {mlp_best_count.get(1, 0)}")
    print(f"总配置数量: {len(df)}")

def main():
    # 输入文件路径
    # input_file = 'zzz/result_long_term_forecast.txt'
    input_file = 'result_long_term_forecast.txt'
    
    # 输出文件路径
    output_file = 'zzz/parsed_results.xlsx'
    
    # 检查输入文件是否存在
    if not os.path.exists(input_file):
        print(f"错误: 找不到输入文件 {input_file}")
        return
    
    print("开始解析结果文件...")
    
    # 解析文件
    results = parse_result_file(input_file)
    
    if not results:
        print("没有找到有效的结果数据")
        return
    
    # 添加最佳配置标记
    results = add_best_filters(results)
    
    # 保存到Excel
    save_to_excel(results, output_file)
    
    # 显示前几行数据预览
    df = pd.DataFrame(results)
    print("\n数据预览:")
    print(df.head())
    
    # 显示最佳配置示例
    overall_best_configs = df[df['Best_Overall'] == 1]
    mlp_best_configs = df[df['Best_MLP'] == 1]
    
    print(f"\n总体最佳配置示例 (共{len(overall_best_configs)}个):")
    print(overall_best_configs[['Dataset', 'Pred_Length', 'MLP_Version', 'Best_Overall', 'Best_MLP', 'MSE', 'MAE']].head(10))
    
    print(f"\nMLP版本内最佳配置示例 (共{len(mlp_best_configs)}个):")
    print(mlp_best_configs[['Dataset', 'Pred_Length', 'MLP_Version', 'Best_Overall', 'Best_MLP', 'MSE', 'MAE']].head(10))

if __name__ == "__main__":
    main()