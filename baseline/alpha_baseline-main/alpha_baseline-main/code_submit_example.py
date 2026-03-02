"""
提交代码框架示例，包括两个部分，训练+预测，实际的代码可以很复杂，但是在编码的过程中需要注意可读性，包括变量命名，和代码结构组织等
最终提交代码的形式是一个文件夹，其中包含：

1. 本文件重命名为 main.py
2. 本文件依赖的所有相关文件
3. 一个 readme 文件以及相关图片，介绍所使用的模型，以及在平台上的评价指标，运行代码的注意事项等
4. 除此之外的文件，一律不要包含在内

注意事项：

1. 代码提交到公司的 Gitlab 平台，便于后续修改，具体操作为新建一个repo，命名为模型名，上传到主分支
2. 加项目权限时需要设置为 Developer
3. 代码依赖中不要出现需要导入绝对路径的模块，这种情况会无法在其它机器运行
4. 仅导入必须导入的模块，如果是为了测试目的需要导入某些模块，可以将这部分导入放在 if __name__ == '__main__': 中
5. 提交的代码需要自己测试好，没有问题，并且结果与之前上传到因子平台的结果是一致的，再提交
6. model_save_prefix 参数是保存模型的文件名前缀，在保存模型时，需要使用这个前缀+自己设置的模型名，注意不要在代码中使用绝对路径保存东西，
   如果要保存信息，一律需要添加前缀 model_save_prefix，否则换一台机器就跑不了了，或者其他人想执行也没有写入的权限
7. 严格按照本文件中的输入输出格式，如果有不明确的地方及时沟通后再提交
"""
import pandas as pd


def train(train_data_with_label: pd.DataFrame, valid_data_with_label: pd.DataFrame,
          num_cols: list, cat_cols: list, label_col: str, device: int,
          model_save_prefix: str) -> str:
    """
    使用给出的训练数据，定义并训练模型，返回训练好的模型路径

    :param train_data_with_label: 训练数据
    :param valid_data_with_label: 验证数据
    :param num_cols: 数值型特征
    :param cat_cols: 类别型特征
    :param label_col: label的列名，基于这个 label 训练模型
    :param device: 训练的设备，如果-1代表不使用显卡，数字代表使用哪张显卡，注意代码中需要根据这个参数来选择用到的显卡
    :param model_save_prefix: 模型保存前缀
    :return: 最终保存的模型路径，注意需要直接给出对应的 epoch
    """

    model_name = 'lru'
    model_path = f'{model_save_prefix}_{model_name}_epoch10.pkl'
    return model_path


def predict(model_path: str, test_data: pd.DataFrame, num_cols: list, cat_cols: list,
            device: int, model_save_prefix: str) -> pd.DataFrame:
    """
    使用训练好的模型进行预测，预测结果组织形式参考 baseline 中提交预测值的格式

    :param model_path: 模型路径，格式与 train 的返回结果一致
    :param test_data: 测试数据，没有 label（如果模型中涉及到使用过去的label来更正预测，比如 TRA 模型，到时会输入带 label 的数据，同时仍然有 label_col 参数）
    :param num_cols: 数值型特征
    :param cat_cols: 类别型特征
    :param device: 预测设备
    :param model_save_prefix: 模型保存前缀
    :return: 测试集上的预测结果
    """
    predictions = pd.DataFrame()
    return predictions
