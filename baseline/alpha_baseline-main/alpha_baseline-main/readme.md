## Task

1. 跑通baseline，公司服务器数据路径 `/mnt/NAS/sda/ShareFolder/all/lixuejian_234/alpha_data`
   ，或下载压缩包：`/mnt/NAS/sda/ShareFolder/all/lixuejian_234/data.zip` （如果传输较慢，可以通过公网传输，具体方式联系公司）
2. 尝试开源模型，并整理结果：https://github.com/microsoft/qlib/tree/main/qlib/contrib/model
3. 在开源模型基础上进一步优化

## 因子评估平台

连接公司 VPN，上传 2022-01-01 到 2023-11-01（参考 `predict.py`）的预测值到 [评估平台](http://192.168.222.245:10231/)，每天最多上传
5 次。  
评价以 **未来 5 日的 RankIC** 为标准。

Baseline 测试的结果如下：

![img.png](resources/baseline_result.jpg)

## 评价标准

- 未来 5 日 RankIC 序列均值 > **0.131**

## 参考资料

- [之前的代码框架](http://192.168.222.202/lixuejian/alpah_framework)
- [量化相关指标介绍.pdf](resources%2F%E6%8C%87%E6%A0%87%E4%BB%8B%E7%BB%8D.pdf)
- [pytorch 代码模板](https://github.com/victoresque/pytorch-template)
- [数据预处理：类别转换为整数](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html)
- [tmux使用手册](https://louiszhai.github.io/2017/09/30/tmux/)
- [华泰人工智能系列之四十：微软AI量化投资平台Qlib体验.pdf](resources%2F%E5%8D%8E%E6%B3%B0%E4%BA%BA%E5%B7%A5%E6%99%BA%E8%83%BD%E7%B3%BB%E5%88%97%E4%B9%8B%E5%9B%9B%E5%8D%81%EF%BC%9A%E5%BE%AE%E8%BD%AFAI%E9%87%8F%E5%8C%96%E6%8A%95%E8%B5%84%E5%B9%B3%E5%8F%B0Qlib%E4%BD%93%E9%AA%8C.pdf)
- [因子选股系列之九十六.pdf](resources%2F%E5%9B%A0%E5%AD%90%E9%80%89%E8%82%A1%E7%B3%BB%E5%88%97%E4%B9%8B%E4%B9%9D%E5%8D%81%E5%85%AD.pdf)
- [图神经网络选股与Qlib实践.pdf](resources%2F%E5%9B%BE%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C%E9%80%89%E8%82%A1%E4%B8%8EQlib%E5%AE%9E%E8%B7%B5.pdf)
- [提升超额收益：另类标签和集成学习.pdf](resources%2F%E6%8F%90%E5%8D%87%E8%B6%85%E9%A2%9D%E6%94%B6%E7%9B%8A%EF%BC%9A%E5%8F%A6%E7%B1%BB%E6%A0%87%E7%AD%BE%E5%92%8C%E9%9B%86%E6%88%90%E5%AD%A6%E4%B9%A0.pdf)
- [机器学习与因子（一）：特征工程算法测评.pdf](resources%2F%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E4%B8%8E%E5%9B%A0%E5%AD%90%EF%BC%88%E4%B8%80%EF%BC%89%EF%BC%9A%E7%89%B9%E5%BE%81%E5%B7%A5%E7%A8%8B%E7%AE%97%E6%B3%95%E6%B5%8B%E8%AF%84.pdf)
