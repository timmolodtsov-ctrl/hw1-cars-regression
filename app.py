"""Streamlit-приложение: оценка стоимости подержанного автомобиля.

Запуск:  streamlit run app.py
"""
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import streamlit as st

from utils import RAW_FEATURES, load_artifact, load_clean_train, predict

st.set_page_config(page_title='Оценка стоимости авто', layout='wide')

BASE_DIR = Path(__file__).resolve().parent


def find_file(name):
    """Ищем файл рядом с app.py: в папке data/ или в корне репозитория."""
    for p in (BASE_DIR / 'data' / name, BASE_DIR / name):
        if p.exists():
            return p
    return None


DATA_PATH = find_file('cars_train.csv')
OWNERS = ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car']


@st.cache_resource
def get_artifact():
    return load_artifact(BASE_DIR / 'model.pickle')


@st.cache_data
def get_train():
    return load_clean_train(DATA_PATH, get_artifact())


art = get_artifact()
if DATA_PATH is None:
    st.error('Не найден файл cars_train.csv: положите его в папку data/ (или в корень репозитория) рядом с app.py.')
    st.stop()
train = get_train()

st.title('Оценка стоимости подержанного автомобиля')
st.caption('Модель: Ridge-регрессия со стандартизацией числовых признаков и OneHot-кодированием категорий. '
           'Цены — в тех же единицах, что в обучающем датасете (рупии).')

if art.get('sklearn_version') != sklearn.__version__:
    st.warning(f"Модель сохранена в scikit-learn {art.get('sklearn_version')}, а сейчас установлена "
               f"{sklearn.__version__}. Если прогнозы выглядят странно, пересоберите окружение по requirements.txt.")

tab_eda, tab_pred, tab_w = st.tabs(['EDA', 'Прогноз цены', 'Веса модели'])

# ---------------------------------------------------------------- EDA
with tab_eda:
    st.subheader('Обучающая выборка после очистки')
    c1, c2, c3 = st.columns(3)
    c1.metric('Объектов', f'{len(train):,}'.replace(',', ' '))
    c2.metric('Медианная цена', f"{train['selling_price'].median():,.0f}".replace(',', ' '))
    c3.metric('Медианный год выпуска', int(train['year'].median()))

    with st.expander('Показать таблицу и описательные статистики'):
        st.dataframe(train.head(100), use_container_width=True)
        st.dataframe(train.describe().T, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown('**Распределение цены**')
        use_log = st.checkbox('Логарифмическая шкала (log цены)', value=True)
        fig, ax = plt.subplots(figsize=(6, 4))
        vals = np.log(train['selling_price']) if use_log else train['selling_price']
        sns.histplot(vals, bins=50, ax=ax)
        ax.set_xlabel('log(selling_price)' if use_log else 'selling_price')
        st.pyplot(fig)
    with right:
        st.markdown('**Корреляции числовых признаков**')
        fig, ax = plt.subplots(figsize=(6, 4))
        corr = train.select_dtypes('number').corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
        st.pyplot(fig)

    left, right = st.columns(2)
    with left:
        st.markdown('**Цена и числовой признак**')
        num_feat = st.selectbox('Признак', ['year', 'km_driven', 'mileage', 'engine', 'max_power'], key='num_feat')
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=train, x=num_feat, y='selling_price', alpha=0.3, s=12, ax=ax)
        ax.set_yscale('log')
        if num_feat == 'km_driven':
            ax.set_xscale('log')
        st.pyplot(fig)
    with right:
        st.markdown('**Цена по категориальному признаку**')
        cat_feat = st.selectbox('Признак', ['fuel', 'seller_type', 'transmission', 'owner', 'seats'], key='cat_feat')
        fig, ax = plt.subplots(figsize=(6, 4))
        order = OWNERS if cat_feat == 'owner' else None
        sns.boxplot(data=train, x=cat_feat, y='selling_price', order=order, ax=ax)
        ax.set_yscale('log')
        ax.tick_params(axis='x', rotation=25)
        st.pyplot(fig)

# ---------------------------------------------------------------- Прогноз
with tab_pred:
    mode = st.radio('Как задать автомобили?', ['Ввести признаки вручную', 'Загрузить CSV-файл'], horizontal=True)

    if mode == 'Ввести признаки вручную':
        with st.form('manual'):
            c1, c2, c3 = st.columns(3)
            year = c1.number_input('Год выпуска', 1980, 2025, 2015)
            km = c1.number_input('Пробег, км', 0, 3_000_000, 70_000, step=1000)
            mileage = c1.number_input('Расход (mileage), kmpl', 0.0, 50.0, 19.0, step=0.1)
            engine = c2.number_input('Объём двигателя, CC', 500, 6000, 1248, step=50)
            power = c2.number_input('Мощность, bhp', 20.0, 500.0, 82.0, step=1.0)
            seats = c2.selectbox('Число мест', [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
            fuel = c3.selectbox('Топливо', ['Diesel', 'Petrol', 'CNG', 'LPG'])
            seller = c3.selectbox('Продавец', ['Individual', 'Dealer', 'Trustmark Dealer'])
            trans = c3.selectbox('Коробка передач', ['Manual', 'Automatic'])
            owner = c3.selectbox('Владельцы', OWNERS)
            submitted = st.form_submit_button('Рассчитать цену')
        if submitted:
            row = pd.DataFrame([{'year': year, 'km_driven': km, 'fuel': fuel, 'seller_type': seller,
                                 'transmission': trans, 'owner': owner, 'mileage': mileage,
                                 'engine': engine, 'max_power': power, 'seats': seats}])
            price = predict(row, art)[0]
            st.success(f'Ориентировочная цена: **{price:,.0f}**'.replace(',', ' '))
            st.caption('Для справки: типичная ошибка модели велика (см. метрики на вкладке «Веса модели»), '
                       'оценка не учитывает марку, комплектацию и состояние.')
    else:
        st.write('Загрузите CSV со столбцами: ' + ', '.join(f'`{c}`' for c in RAW_FEATURES) +
                 '. Столбцы `mileage`, `engine`, `max_power` могут быть с единицами измерения (как в исходных данных). '
                 'Лишние столбцы (`name`, `torque`, `selling_price`) игнорируются.')
        file = st.file_uploader('CSV-файл', type='csv')
        if file is not None:
            try:
                data = pd.read_csv(file)
                data['predicted_price'] = predict(data, art).round(0)
                st.dataframe(data, use_container_width=True)
                if 'selling_price' in data.columns:
                    err = (data['predicted_price'] - data['selling_price']).abs() / data['selling_price']
                    st.info(f"В файле есть реальные цены: доля прогнозов в пределах ±10% — {(err <= 0.1).mean():.1%}")
                buf = io.StringIO()
                data.to_csv(buf, index=False)
                st.download_button('Скачать результат (CSV)', buf.getvalue(), 'predictions.csv', 'text/csv')
            except Exception as e:  # понятное сообщение вместо трейсбэка
                st.error(f'Не удалось обработать файл: {e}')

# ---------------------------------------------------------------- Веса
with tab_w:
    st.subheader('Коэффициенты обученной модели')
    st.write('Числовые признаки стандартизованы: коэффициент показывает, на сколько в среднем меняется цена '
             'при росте признака на одно стандартное отклонение. Для категорий коэффициент - разница цены '
             'относительно базовой категории (она отброшена при кодировании). Чем больше коэффициент по модулю, тем важнее признак.')
    coefs = pd.DataFrame({'feature': art['feature_names'], 'coef': art['coefficients']})
    top_n = st.slider('Сколько признаков показать', 5, len(coefs), min(15, len(coefs)))
    shown = coefs.reindex(coefs['coef'].abs().sort_values(ascending=False).index).head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * top_n + 1))
    ax.barh(shown['feature'], shown['coef'], color=np.where(shown['coef'] >= 0, 'tab:blue', 'tab:red'))
    ax.axvline(0, color='k', lw=0.8)
    ax.set_xlabel('коэффициент (изменение цены)')
    st.pyplot(fig)
    st.dataframe(coefs.sort_values('coef', key=abs, ascending=False).round(4), use_container_width=True)

    st.subheader('Качество моделей на test')
    st.dataframe(pd.DataFrame(art['metrics']).set_index('модель'), use_container_width=True)
