
#streamlit run app.py
#C:\Users\孙冰\Desktop\streamlit-demo

import streamlit as st
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
# 设置页面标题
st.set_page_config(
    page_title="ML演示平台",
    page_icon="🤖",
    layout="wide"
)

# 应用标题
st.title("🤖 机器学习演示平台")
st.markdown("---")

# 侧边栏 - 参数配置
with st.sidebar:
    st.header("⚙️ 参数设置")
    
    # 样本数量选择
    sample_size = st.slider(
        "选择样本数量", 
        min_value=10, 
        max_value=200, 
        value=50,
        help="生成训练数据的数量"
    )
    
    # 噪声水平
    noise_level = st.slider(
        "噪声水平", 
        min_value=0.0, 
        max_value=1.0, 
        value=0.2,
        step=0.05
    )
    
    # 选择模型
    model_type = st.selectbox(
        "选择模型类型",
        ["线性回归", "多项式回归(2阶)", "多项式回归(3阶)"]
    )
    
    # 预测输入
    st.markdown("---")
    st.subheader("🔮 预测")
    predict_value = st.number_input(
        "输入X值进行预测",
        value=5.0,
        step=0.5
    )

# 生成模拟数据
def generate_data(n_samples=50, noise=0.1):
    np.random.seed(42)
    X = np.random.rand(n_samples) * 10  # 0-10之间的随机数
    y = 2 * X + 1 + np.random.randn(n_samples) * noise * 10
    
    # 添加一些非线性
    if model_type != "线性回归":
        y = y + 0.3 * X**2
    
    return X.reshape(-1, 1), y

# 主内容区域
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 训练数据可视化")
    
    # 生成数据
    X, y = generate_data(sample_size, noise_level)
    
    # 创建DataFrame显示
    df = pd.DataFrame({
        '特征X': X.flatten(),
        '目标y': y
    })
    
    # 显示前5行数据
    st.write("**数据预览：**")
    st.dataframe(df.head(), use_container_width=True)
    
    # 训练模型
    if model_type == "线性回归":
        model = LinearRegression()
        model.fit(X, y)
        degree = 1
    else:
        from sklearn.preprocessing import PolynomialFeatures
        from sklearn.pipeline import make_pipeline
        
        degree = 2 if "2阶" in model_type else 3
        model = make_pipeline(
            PolynomialFeatures(degree=degree),
            LinearRegression()
        )
        model.fit(X, y)
    
    # 绘制结果
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # 散点图
    ax.scatter(X, y, alpha=0.6, label='训练数据', color='blue')
    
    # 预测线
    X_line = np.linspace(0, 10, 100).reshape(-1, 1)
    y_pred = model.predict(X_line)
    ax.plot(X_line, y_pred, 'r-', linewidth=2, label='模型预测')
    
    ax.set_xlabel('特征 X')
    ax.set_ylabel('目标 y')
    ax.set_title(f'{model_type} 拟合结果')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    st.pyplot(fig)

with col2:
    st.subheader("📈 模型信息")
    
    # 显示模型参数
    st.write(f"**模型类型：** {model_type}")
    st.write(f"**训练样本数：** {sample_size}")
    st.write(f"**特征维度：** 1")
    
    # 显示模型系数
    if model_type == "线性回归":
        st.write(f"**截距：** {model.intercept_:.3f}")
        st.write(f"**系数：** {model.coef_[0]:.3f}")
    else:
        st.write("**多项式回归系数：**")
        # 获取多项式回归的系数
        if degree == 2:
            coef_text = "y = a + bX + cX²"
        else:
            coef_text = "y = a + bX + cX² + dX³"
        st.code(coef_text, language="python")
    
    st.markdown("---")
    
    # 进行预测
    if predict_value is not None:
        X_pred = np.array([[predict_value]])
        y_pred_value = model.predict(X_pred)[0]
        
        st.metric(
            label=f"预测结果 (X={predict_value})",
            value=f"{y_pred_value:.3f}",
            delta=f"模型预测值"
        )
        
        # 显示预测解释
        st.info(f"""
        **预测解释：**
        - 当特征 X = {predict_value} 时
        - 模型预测目标 y ≈ {y_pred_value:.3f}
        """)
    
    st.markdown("---")
    
    # 模型评估
    from sklearn.metrics import mean_squared_error, r2_score
    
    y_pred_train = model.predict(X)
    mse = mean_squared_error(y, y_pred_train)
    r2 = r2_score(y, y_pred_train)
    
    st.write("**模型性能：**")
    col_mse, col_r2 = st.columns(2)
    with col_mse:
        st.metric("均方误差(MSE)", f"{mse:.3f}")
    with col_r2:
        st.metric("R²分数", f"{r2:.3f}")

# 底部信息
st.markdown("---")
with st.expander("ℹ️ 使用说明"):
    st.markdown("""
    1. **在侧边栏调整参数**：可以调整样本数量、噪声水平
    2. **选择模型类型**：尝试不同复杂度的模型
    3. **输入预测值**：在侧边栏输入X值进行实时预测
    4. **查看结果**：左侧显示可视化，右侧显示模型详情
    
    **这是一个演示应用，展示了：**
    - Streamlit的基本组件使用
    - 机器学习模型训练和预测
    - 实时交互和数据可视化
    """)

st.caption("💡 提示：修改参数后，模型会自动重新训练并更新结果")
