<div align="center">

# <a href="https://www.ucloud.cn/site/active/gpu.html?cps_code=nU6Jgidy8SCvUYfm6ru12" style="text-decoration: none; border-bottom: none; color: #27ae60;">点击此处邀请链接注册，新用户选用云服务器后可进群领取10元</a>
![ucloud_signup1](../images/ucloud_signup1.png)
![ucloud_signup2](../images/ucloud_signup2.png)
</div>

# 1 GPU云服务器选取
点击上方链接跳转且注册之后，再次点击链接回到云服务器选择界面，本项目作者使用的机型如下 <br>
注意：Tesla T4效率很低，如果不是为了最低成本尝试分布式运行，不建议选择，推荐4090单卡或多卡 <br>
![ucloud_4090](../images/ucloud_4090.png)
![ucloud_t4](../images/ucloud_t4.png)
建议选择Turing以上架构的显卡，即40系、30系、Tesla T4或更高级的GPU；不建议使用volta及更旧架构的GPU，比如Tesla V100、Tesla P40，可能遇到兼容性问题等。

# 2 镜像选取
自己会搞linux的同学可以选自己喜欢的系统，小白和担心有兼容性问题的同学照着截图的选，100%不会有问题。
![ucloud_centos9](../images/ucloud_centos9.png)

# 3 空服务器依赖安装
以下操作步骤基于上面截图选择的CentOS9镜像实操验证过。

## 3.1 先换源提高下载速度（可选）
先备份原始文件
```bash
cp /etc/yum.repos.d/CentOS-Linux-BaseOS.repo /etc/yum.repos.d/CentOS-Linux-BaseOS.repo.bak
cp /etc/yum.repos.d/CentOS-Linux-AppStream.repo /etc/yum.repos.d/CentOS-Linux-AppStream.repo.bak
```
编辑CentOS-Linux-BaseOS.repo文件：
```bash
vim /etc/yum.repos.d/CentOS-Linux-BaseOS.repo
```
清空后粘贴
```
[baseos]
name=CentOS Stream $releasever - BaseOS
baseurl=https://mirrors.aliyun.com/centos-stream/$stream/BaseOS/$basearch/os/
gpgcheck=1
gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-centosofficial
enabled=1

[baseos-debuginfo]
name=CentOS Stream $releasever - BaseOS - Debug
baseurl=https://mirrors.aliyun.com/centos-stream/$stream/BaseOS/$basearch/debug/tree/
gpgcheck=1
gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-centosofficial
enabled=0

[baseos-source]
name=CentOS Stream $releasever - BaseOS - Source
baseurl=https://mirrors.aliyun.com/centos-stream/$stream/BaseOS/source/tree/
gpgcheck=1
gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-centosofficial
enabled=0
```
编辑CentOS-Linux-AppStream.repo文件：
```bash
vim /etc/yum.repos.d/CentOS-Linux-AppStream.repo
```
清空后粘贴
```
[appstream]
name=CentOS Stream $releasever - AppStream
baseurl=https://mirrors.aliyun.com/centos-stream/$stream/AppStream/$basearch/os/
gpgcheck=1
gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-centosofficial
enabled=1

[appstream-debuginfo]
name=CentOS Stream $releasever - AppStream - Debug
baseurl=https://mirrors.aliyun.com/centos-stream/$stream/AppStream/$basearch/debug/tree/
gpgcheck=1
gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-centosofficial
enabled=0

[appstream-source]
name=CentOS Stream $releasever - AppStream - Source
baseurl=https://mirrors.aliyun.com/centos-stream/$stream/AppStream/source/tree/
gpgcheck=1
gpgkey=file:///etc/pki/rpm-gpg/RPM-GPG-KEY-centosofficial
enabled=0
```
保存文件后生效命令：
```bash
dnf clean all && dnf makecache
```

## 3.2 升级系统

```bash
sudo dnf update -y
```
升级完需要reboot
```bash
reboot
```

## 3.3 安装gpu驱动

编辑文件追加内容
```bash
vim /usr/lib/modprobe.d/dist-blacklist.conf
```
粘贴到最下方后保存
```
blacklist nouveau
options nouveau modeset=0
```
重启一下系统
```bash
reboot
```
reboot后检查以下命令结果，预期为空
```bash
lsmod | grep nouveau
```
安装编译相关组件
```bash
dnf install -y kernel-devel gcc gcc-c++ make
```
从[NVIDIA官网GPU驱动](https://www.nvidia.com/en-us/drivers/)搜索和下载驱动文件，选择linux的64位版本

![gpudriver1](../images/gpudriver1.png)

下载后上传到linux服务器上修改执行权限，版本号以实际为准
```bash
chmod a+x ./NVIDIA-Linux-x86_64-620.70.06.run
```
开始安装GPU驱动
```bash
sudo sh ./NVIDIA-Linux-x86_64-620.70.06.run
```
在这个过程里会弹出对话框，只有OK的直接回车，带选择的按下图勾选

![gpudriver2](../images/gpudriver2.png)

![gpudriver3](../images/gpudriver3.png)

![gpudriver4](../images/gpudriver4.png)

安装完成通过如下命令后检查，会有显卡信息打印出来
```bash
nvidia-smi
```
重启一下系统
```bash
reboot
```

## 3.4 安装CUDA

执行 nvidia-smi 看到右上角的 CUDA Version，只是「驱动支持的最高 CUDA 版本」，因此需要单独安装Cuda
[CUDA Toolkit版本大全](https://developer.nvidia.com/cuda-toolkit-archive)
![cuda1](../images/cuda1.png)

粘贴执行就是下载和安装一起做，下载可能会比较慢
![cuda2](../images/cuda2.png)

安装时弹框需要手动输入
![cuda3](../images/cuda3.png)

安装完成通过如下命令后检查，显卡信息右上角就是cuda版本
```bash
nvidia-smi
```
![cuda4](../images/cuda4.png)

## 3.5 安装miniconda
在linux服务器上直接执行下载命令
```bash
wget <https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh>
```
更改执行权限
```bash
chmod 755 [Miniconda3-latest-Linux-x86_64.sh](https://Miniconda3-latest-Linux-x86_64.sh)
```
安装miniconda
```bash
./Miniconda3-latest-Linux-x86_64.sh
```
编辑配置文件换源
```bash
vim /root/miniconda3/.condarc
```
清空后粘贴
```
channels:
  - defaults
show_channel_urls: true
default_channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/msys2
custom_channels:
  conda-forge: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
  pytorch: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
```
安装命令自动补全小工具，可以按tab补全命令
yes | conda install -c conda-forge conda-bash-completion
此时重开一个ssh窗口conda命令就有了，然后升级conda
```bash
conda clean -i
yes | conda update conda
```
创建并激活conda环境
```bash
yes | conda create --name tinyspark
conda activate tinyspark
```
修改环境变量，这样打开新的终端界面，将会自动进入tinyspark虚拟环境，不用每次手动激活
```bash
vim ~/.bashrc
```
最后一行追加 conda activate tinyspark 并保存
激活环境变量
```bash
source ~/.bashrc
```

## 3.6 安装python

```bash
conda install python=3.12 -y
```
pip换源
```bash
pip config set global.index-url <https://mirrors.aliyun.com/pypi/simple>
pip config set install.trusted-host pypi.tuna.tsinghua.edu.cn
```

## 3.7 安装PyTorch

[PyTorch官网](https://pytorch.org/)
版本以官网实际为准，复制命令执行下载
![torch1](../images/torch1.png)
下载速度比较慢，如果实在下载速度太慢，换阿里源：
```bash
pip3 install torch torchvision -f https://mirrors.aliyun.com/pytorch-wheels/cu132
```

## 3.8 重启系统

```bash
reboot
```
检查PyTorch安装情况，能打印版本信息
```bash
python -c "import torch; print(torch.__version__)"
```

## 3.9 安装git
```bash
sudo yum install git
```

# 二 预训练依赖安装

打开新的终端界面，此时属于root用户登录进来的场景

## 1、环境变量

修改环境变量确定默认的虚拟环境（可以不做）

vim ~/.bashrc 追加conda activate tinyspark并生效：source ~/.bashrc

打开新的终端界面，将会自动进入tinyspark虚拟环境

## 2、制作快速停止命令

用于后续快速停止训练进程

[图片]

chmod +x killtrain.sh

sudo mv killtrain.sh /usr/local/bin/killtrain

## 3、安装项目依赖

pip install -r requirements.txt

此时cursor要重新选择右下角的Python Interpreter，指向tinyspark

## 4、登录wandb

wandb login -relogin

注意：这里只是离线登录，大概率需要科学上网才能训练时连上。这里必须找国内替代品。
