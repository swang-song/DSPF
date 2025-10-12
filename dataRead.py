import os
import re
import pandas as pd
from pathlib import Path
import glob

def parse_filename_and_content(filepath):
    """解析文件名和内容，提取训练参数和结果"""
    
    # 从路径提取信息
    path_parts = Path(filepath).parts
    dataset = path_parts[-2]  # 如 'solar', 'weather', 'ETTh1', 'ETTh2'
    filename = Path(filepath).stem
    
    # 解析文件名
    parsed_info = {
        'dataset': dataset,
        'filename': filename,
        'model': 'iTransformer',  # 从路径可知
        'seq_len': None,
        'pred_len': None,
        'strategy': None,
        'decouple_mlp_layers': None,
        'decouple_include_normalized': None,
        'decouple_include_timestamp': None,
        'decouple_use_ve': None,
        'decouple_ve_dim': None,
        'training_status': 'Unknown',
        'mse': None,
        'mae': None,
        'train_epochs': None,
        'patience': None
    }
    
    # 基本解析文件名格式：dataset_seqlen_predlen_strategy...
    filename_parts = filename.split('_')
    if len(filename_parts) >= 4:
        parsed_info['seq_len'] = filename_parts[1] if filename_parts[1].isdigit() else None
        parsed_info['pred_len'] = filename_parts[2] if filename_parts[2].isdigit() else None
        
        # 提取strategy部分
        strategy_part = '_'.join(filename_parts[3:])
        
        # 处理不同的strategy格式
        if 'Decouple' in strategy_part:
            parsed_info['strategy'] = 'Decouple'
            
            # 根据run.py的命名规则解析Decouple参数
            # 格式: Decouple_mlp{layers}_norm{normalized}_time{timestamp}_ve{use_ve}_dim{ve_dim}
            
            # 提取mlp layers
            mlp_match = re.search(r'mlp(\d+)', strategy_part)
            if mlp_match:
                parsed_info['decouple_mlp_layers'] = int(mlp_match.group(1))
            
            # 提取norm (normalized)
            norm_match = re.search(r'norm([01])', strategy_part)
            if norm_match:
                parsed_info['decouple_include_normalized'] = bool(int(norm_match.group(1)))
            
            # 提取time (timestamp)
            time_match = re.search(r'time([01])', strategy_part)
            if time_match:
                parsed_info['decouple_include_timestamp'] = bool(int(time_match.group(1)))
            
            # 提取ve (use_ve)
            ve_match = re.search(r've([01])', strategy_part)
            if ve_match:
                parsed_info['decouple_use_ve'] = bool(int(ve_match.group(1)))
            
            # 提取dim (ve_dim)
            dim_match = re.search(r'dim(\d+)', strategy_part)
            if dim_match:
                parsed_info['decouple_ve_dim'] = int(dim_match.group(1))
                
        else:
            parsed_info['strategy'] = strategy_part
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 解析Args部分，提取更多参数（作为backup，优先使用文件名解析的结果）
        args_match = re.search(r'Namespace\((.*?)\)', content, re.DOTALL)
        if args_match:
            args_str = args_match.group(1)
            
            # 提取train_epochs
            epochs_match = re.search(r'train_epochs=(\d+)', args_str)
            if epochs_match:
                parsed_info['train_epochs'] = int(epochs_match.group(1))
            
            # 提取patience
            patience_match = re.search(r'patience=(\d+)', args_str)
            if patience_match:
                parsed_info['patience'] = int(patience_match.group(1))
            
            # 如果文件名解析失败，从Args中提取decouple相关参数作为backup
            if parsed_info['strategy'] == 'Decouple':
                if parsed_info['decouple_mlp_layers'] is None and 'decouple_mlp_layers=' in args_str:
                    mlp_match = re.search(r'decouple_mlp_layers=(\d+)', args_str)
                    if mlp_match:
                        parsed_info['decouple_mlp_layers'] = int(mlp_match.group(1))
                
                if parsed_info['decouple_include_normalized'] is None and 'decouple_include_normalized=' in args_str:
                    norm_match = re.search(r'decouple_include_normalized=(\d+)', args_str)
                    if norm_match:
                        parsed_info['decouple_include_normalized'] = bool(int(norm_match.group(1)))
                
                if parsed_info['decouple_include_timestamp'] is None and 'decouple_include_timestamp=' in args_str:
                    time_match = re.search(r'decouple_include_timestamp=(\d+)', args_str)
                    if time_match:
                        parsed_info['decouple_include_timestamp'] = bool(int(time_match.group(1)))
                
                if parsed_info['decouple_use_ve'] is None and 'decouple_use_ve=' in args_str:
                    ve_match = re.search(r'decouple_use_ve=(\d+)', args_str)
                    if ve_match:
                        parsed_info['decouple_use_ve'] = bool(int(ve_match.group(1)))
                
                if parsed_info['decouple_ve_dim'] is None and 'decouple_ve_dim=' in args_str:
                    dim_match = re.search(r'decouple_ve_dim=(\d+)', args_str)
                    if dim_match:
                        parsed_info['decouple_ve_dim'] = int(dim_match.group(1))
        
        # 检查训练状态
        if 'Early stopping' in content:
            parsed_info['training_status'] = 'Early Stopping'
        elif parsed_info['train_epochs'] and f"epoch: {parsed_info['train_epochs']}" in content:
            parsed_info['training_status'] = 'Completed All Epochs'
        elif '>>>>>testing' in content:
            parsed_info['training_status'] = 'Completed'
        else:
            parsed_info['training_status'] = 'Incomplete'
        
        # 提取MSE和MAE
        mse_mae_pattern = r'mse:([\d\.]+),\s*mae:([\d\.]+)'
        mse_mae_match = re.search(mse_mae_pattern, content)
        
        if mse_mae_match:
            parsed_info['mse'] = float(mse_mae_match.group(1))
            parsed_info['mae'] = float(mse_mae_match.group(2))
        
    except Exception as e:
        print(f"Error processing {filepath}: {e}")
        parsed_info['training_status'] = 'Error'
    
    return parsed_info

def process_all_logs(base_path):
    """处理所有训练日志文件"""
    
    # 查找所有txt文件
    txt_files = glob.glob(os.path.join(base_path, "**", "*.txt"), recursive=True)
    
    results = []
    
    for txt_file in txt_files:
        print(f"Processing: {txt_file}")
        parsed_info = parse_filename_and_content(txt_file)
        
        # 只保留完整训练的结果
        if parsed_info['training_status'] in ['Early Stopping', 'Completed All Epochs', 'Completed'] and \
           parsed_info['mse'] is not None and parsed_info['mae'] is not None:
            results.append(parsed_info)
            print(f"✓ Successfully extracted: MSE={parsed_info['mse']:.6f}, MAE={parsed_info['mae']:.6f}")
        else:
            print(f"✗ Skipped: {parsed_info['training_status']}, MSE={parsed_info['mse']}, MAE={parsed_info['mae']}")
    
    return results

def save_to_excel(results, output_path):
    """保存结果到Excel文件"""
    
    if not results:
        print("No valid results to save!")
        return
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 重新排列列的顺序，便于筛选（添加decouple_ve_dim）
    columns_order = [
        'dataset', 'model', 'seq_len', 'pred_len', 'strategy',
        'decouple_mlp_layers', 'decouple_include_normalized', 'decouple_include_timestamp', 
        'decouple_use_ve', 'decouple_ve_dim',
        'mse', 'mae', 'filename'
    ]
    
    # 确保所有列都存在
    for col in columns_order:
        if col not in df.columns:
            df[col] = None
    
    df = df[columns_order]
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 保存到Excel
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Training_Results', index=False)
        
        # 获取工作表对象以设置自动筛选
        worksheet = writer.sheets['Training_Results']
        worksheet.auto_filter.ref = worksheet.dimensions
    
    print(f"Results saved to: {output_path}")
    print(f"Total valid results: {len(df)}")
    
    # 显示统计信息
    print("\n=== Summary ===")
    print(f"Datasets: {df['dataset'].value_counts().to_dict()}")
    print(f"Strategies: {df['strategy'].value_counts().to_dict()}")

def main():
    # 使用相对路径
    base_path = "./results/terminal"
    output_path = "./zzz/results/training_results.xlsx"
    
    # 处理所有日志
    print("Starting to process training logs...")
    results = process_all_logs(base_path)
    
    # 保存结果
    save_to_excel(results, output_path)

if __name__ == "__main__":
    main()