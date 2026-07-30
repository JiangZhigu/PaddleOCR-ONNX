"""下载官方 SLANet_plus ONNX 模型 (ModelScope) 并替换本地损坏版本"""
import os, shutil, sys
sys.stdout.reconfigure(encoding='utf-8')

MODEL_DIR = r"f:\py\PaddleOCR-ONNX\models\SLANet_plus"
TEMP_DIR = r"f:\py\PaddleOCR-ONNX\models\SLANet_plus\._____temp"

def main():
    # 1. 备份当前损坏的 ONNX
    broken_path = os.path.join(MODEL_DIR, "inference.onnx")
    backup_path = os.path.join(MODEL_DIR, "inference_broken_backup.onnx")
    if os.path.exists(broken_path):
        old_size = os.path.getsize(broken_path)
        shutil.move(broken_path, backup_path)
        print(f"[1] 备份旧 ONNX → inference_broken_backup.onnx ({old_size} bytes)")
    
    # 2. 从 ModelScope 下载官方 ONNX
    from modelscope import snapshot_download
    
    print(f"[2] 从 ModelScope 下载 PaddlePaddle/SLANet_plus_onnx ...")
    try:
        result_dir = snapshot_download(
            repo_id="PaddlePaddle/SLANet_plus_onnx",
            local_dir=TEMP_DIR,
        )
        print(f"    下载完成, 临时目录: {result_dir}")
    except Exception as e:
        print(f"    ❌ 下载失败: {e}")
        # 恢复备份
        if os.path.exists(backup_path):
            shutil.move(backup_path, broken_path)
        return False
    
    # 3. 查找下载的 ONNX 文件
    onnx_files = []
    for root, dirs, files in os.walk(TEMP_DIR):
        for f in files:
            if f.endswith('.onnx'):
                onnx_files.append(os.path.join(root, f))
    
    if not onnx_files:
        print("[3] ❌ 未找到 ONNX 文件! 列出临时目录内容:")
        for root, dirs, files in os.walk(TEMP_DIR):
            for f in files:
                print(f"    {os.path.join(root, f)}")
        if os.path.exists(backup_path):
            shutil.move(backup_path, broken_path)
        return False
    
    # 4. 复制 ONNX 到模型目录
    onnx_src = onnx_files[0]
    onnx_size = os.path.getsize(onnx_src)
    shutil.copy2(onnx_src, broken_path)
    print(f"[3] 安装官方 ONNX → inference.onnx ({onnx_size} bytes)")
    print(f"    大小变化: {backup_path} → {onnx_src}")
    old_size = os.path.getsize(backup_path)
    if old_size == onnx_size:
        print(f"    ⚠ 新旧文件大小相同 ({onnx_size} bytes) — 可能是同一个模型")
    else:
        print(f"    ✅ 文件大小不同! 旧={old_size} vs 新={onnx_size}")
    
    # 5. 复制 inference.yml（如果官方版本有更新）
    yml_files = []
    for root, dirs, files in os.walk(TEMP_DIR):
        for f in files:
            if f == 'inference.yml':
                yml_files.append(os.path.join(root, f))
    if yml_files:
        yml_dest = os.path.join(MODEL_DIR, "inference_official.yml")
        shutil.copy2(yml_files[0], yml_dest)
        print(f"[4] 保存官方 inference.yml → inference_official.yml")
    
    # 6. 清理临时目录
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print(f"[5] 清理临时目录完成")
    
    # 7. 验证
    print(f"\n=== 最终模型目录 ===")
    for f in sorted(os.listdir(MODEL_DIR)):
        fp = os.path.join(MODEL_DIR, f)
        if os.path.isfile(fp):
            print(f"  {f}: {os.path.getsize(fp):,} bytes")
    
    return True

if __name__ == '__main__':
    ok = main()
    sys.exit(0 if ok else 1)
