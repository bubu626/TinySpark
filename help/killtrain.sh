processes=$(ps x | grep "pretrain_deepseek_v3.py" | grep -v grep | awk '{print $1}')
if [ ! -z "$processes" ]; then
    kill -9 $processes
    echo "已终止训练进程"
fi
