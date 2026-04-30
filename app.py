#!/usr/bin/env python
# coding=utf-8

import os
import re
import csv
import time
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
from itertools import combinations
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import jieba

warnings.filterwarnings('ignore')

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

CITY_CODES = {
    '北京': '010000',
    '上海': '020000',
    '广州': '030200',
    '深圳': '040000'
}

CITY_NAMES = ['北京', '上海', '广州', '深圳']

SKILLS = [
    'Python', 'Java', 'Go', 'Rust', 'C++', 'C#', 'JavaScript', 'TypeScript',
    'Django', 'Flask', 'FastAPI', 'Tornado', 'Spring', 'SpringBoot',
    'MySQL', 'PostgreSQL', 'Oracle', 'MongoDB', 'Redis', 'SQLite',
    'Linux', 'Windows', 'Docker', 'Kubernetes', 'AWS', 'Azure',
    'Git', 'SVN', 'RESTful', 'GraphQL', 'API',
    'Spark', 'Hadoop', 'Kafka', 'Elasticsearch',
    '机器学习', '深度学习', '人工智能', '数据挖掘', '数据分析',
    '爬虫', '自动化', '测试', '运维', '安全', '全栈',
    '前端', '后端', '移动端', '嵌入式'
]

JOB_CATEGORIES = {
    'Python开发工程师': ['python开发', 'python工程师', 'python高级', '资深python'],
    'Java开发工程师': ['java开发', 'java工程师', 'java高级'],
    'Web开发工程师': ['web开发', '前端开发', '后端开发', '全栈开发'],
    '数据工程师': ['数据工程师', '数据开发', '数据挖掘', '数据分析', '大数据'],
    '算法工程师': ['算法工程师', '机器学习', '深度学习', '人工智能', 'ai'],
    '测试工程师': ['测试工程师', '自动化测试', '软件测试', 'qa'],
    '运维工程师': ['运维工程师', 'devops', '运维开发', '系统运维'],
    '爬虫工程师': ['爬虫工程师', '爬虫开发', '数据抓取'],
    '嵌入式工程师': ['嵌入式开发', '嵌入式工程师'],
    '安全工程师': ['安全工程师', '网络安全', '信息安全'],
    '其他开发工程师': ['开发工程师', '软件工程师', '程序员']
}

@st.cache_data
def load_salary_data():
    salary_file = os.path.join(DATA_DIR, 'post_salary.csv')
    if not os.path.exists(salary_file):
        return pd.DataFrame()
    
    data = []
    with open(salary_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                try:
                    salary = float(row[0])
                    post = row[2]
                    locate = row[1]
                    city = '异地'
                    for cn in CITY_NAMES:
                        if cn in locate:
                            city = cn
                            break
                    data.append({
                        'salary': salary,
                        'post': post,
                        'locate': locate,
                        'city': city
                    })
                except:
                    continue
    
    return pd.DataFrame(data)

@st.cache_data
def load_skill_counter():
    counter_file = os.path.join(DATA_DIR, 'post_pre_desc_counter.csv')
    if not os.path.exists(counter_file):
        return {}
    
    counter = {}
    with open(counter_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                try:
                    counter[row[0].lower()] = int(row[1])
                except:
                    continue
    
    return counter

@st.cache_data
def load_post_data():
    salary_locate_file = os.path.join(DATA_DIR, 'post_salary_locate.csv')
    if not os.path.exists(salary_locate_file):
        return pd.DataFrame()
    
    data = []
    with open(salary_locate_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                salary_range = row[0]
                post = row[1]
                locate = row[2]
                city = '异地'
                for cn in CITY_NAMES:
                    if cn in locate:
                        city = cn
                        break
                data.append({
                    'salary_range': salary_range,
                    'post': post,
                    'locate': locate,
                    'city': city
                })
    
    return pd.DataFrame(data)

def classify_job_title(title):
    title_lower = title.lower()
    
    for category, keywords in JOB_CATEGORIES.items():
        for keyword in keywords:
            if keyword.lower() in title_lower:
                return category
    
    return '其他'

def extract_skills(text):
    text_lower = text.lower()
    found_skills = []
    for skill in SKILLS:
        if skill.lower() in text_lower:
            found_skills.append(skill)
    return found_skills

def run_spider(keyword, cities, progress_bar, status_text):
    try:
        import requests
        from bs4 import BeautifulSoup
        from queue import Queue
        import threading
        
        city_codes_list = [CITY_CODES[c] for c in cities if c in CITY_CODES]
        city_codes_str = '%252C'.join(city_codes_list)
        
        HEADERS = {
            "X-Requested-With": "XMLHttpRequest",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; WOW64) AppleWebKit/537.36"
            "(KHTML, like Gecko) Chrome/56.0.2924.87 Safari/537.36",
        }
        
        all_jobs = []
        total_pages = 5
        
        for page in range(1, total_pages + 1):
            progress = page / total_pages
            progress_bar.progress(progress)
            status_text.text(f"正在爬取第 {page}/{total_pages} 页数据...")
            
            try:
                url = (
                    f"http://search.51job.com/list/{city_codes_str}"
                    f",000000,0000,00,9,99,{keyword},2,{page}.html"
                    f"?lang=c&stype=1&postchannel=0000"
                    f"&workyear=99&cotype=99&degreefrom=99&jobterm=99"
                    f"&companysize=99&lonlat=0%2C0&radius=-1&ord_field=0"
                    f"&confirmdate=9&fromType=1&dibiaoid=0"
                    f"&address=&line=&specialarea=00&from=&welfare="
                )
                
                resp = requests.get(url, headers=HEADERS, timeout=10)
                html = resp.content.decode("gbk", errors='ignore')
                bs = BeautifulSoup(html, "lxml")
                
                dw_table = bs.find("div", class_="dw_table")
                if not dw_table:
                    continue
                
                els = dw_table.find_all("div", class_="el")
                for b in els:
                    try:
                        href = b.find("a")["href"]
                        post = b.find("a")["title"]
                        locate = b.find("span", class_="t3").text if b.find("span", class_="t3") else ""
                        salary = b.find("span", class_="t4").text if b.find("span", class_="t4") else ""
                        
                        if salary and '元/天' not in salary:
                            all_jobs.append({
                                "href": href,
                                "post": post,
                                "locate": locate,
                                "salary": salary
                            })
                    except Exception:
                        pass
            except Exception as e:
                status_text.text(f"警告: 第 {page} 页爬取失败 - {str(e)}")
                continue
        
        progress_bar.progress(0.8)
        status_text.text("正在保存数据...")
        
        if all_jobs:
            with open(os.path.join(DATA_DIR, 'post_salary_locate.csv'), 'w+', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                for job in all_jobs:
                    writer.writerow([job['salary'], job['post'], job['locate']])
            
            processed_salaries = process_salary_data(all_jobs)
            
            with open(os.path.join(DATA_DIR, 'post_salary.csv'), 'w+', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                for s in processed_salaries:
                    writer.writerow(s)
            
            post_counter = Counter([j['post'] for j in all_jobs])
            with open(os.path.join(DATA_DIR, 'post_pre_counter.csv'), 'w+', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(post_counter.most_common())
        
        progress_bar.progress(1.0)
        status_text.text(f"爬取完成！共获取 {len(all_jobs)} 条有效数据")
        return True
        
    except Exception as e:
        status_text.text(f"爬取失败: {str(e)}")
        return False

def process_salary_data(jobs):
    processed = []
    
    for job in jobs:
        salary = job['salary']
        post = job['post']
        locate = job['locate']
        
        if not salary:
            continue
        
        calc = None
        
        if "万/月" in salary:
            s = salary[:-3].split("-")
            if len(s) == 2:
                try:
                    calc = round((float(s[1]) - float(s[0])) * 0.4 + float(s[0]), 1)
                except:
                    continue
        elif "万/年" in salary:
            s = salary[:-3].split("-")
            if len(s) == 2:
                try:
                    calc = round(((float(s[1]) - float(s[0])) * 0.4 + float(s[0])) / 12, 1)
                except:
                    continue
        elif "千/月" in salary:
            s = salary[:-3].split("-")
            if len(s) == 2:
                try:
                    calc = round(((float(s[1]) - float(s[0])) * 0.4 + float(s[0])) / 10, 1)
                except:
                    continue
        
        if calc:
            processed.append([calc, post, locate])
    
    return processed

def render_spider_control():
    st.header("🔍 爬虫控制")
    
    col1, col2 = st.columns(2)
    
    with col1:
        keyword = st.text_input("搜索关键词", value="Python")
    
    with col2:
        selected_cities = st.multiselect(
            "选择城市",
            CITY_NAMES,
            default=CITY_NAMES
        )
    
    if not selected_cities:
        st.warning("请至少选择一个城市")
        return
    
    if st.button("开始爬取数据", type="primary"):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        with st.spinner("正在爬取数据..."):
            success = run_spider(keyword, selected_cities, progress_bar, status_text)
        
        if success:
            st.success("数据爬取成功！已保存到 data 目录")
            st.cache_data.clear()
        else:
            st.error("爬取过程中出现错误")

def render_data_analysis():
    st.header("📊 数据分析")
    
    df = load_salary_data()
    
    if df.empty:
        st.warning("暂无数据，请先爬取数据或使用示例数据")
        return
    
    tab1, tab2, tab3 = st.tabs(["岗位分布", "薪资分布", "城市对比"])
    
    with tab1:
        st.subheader("各城市岗位数量分布")
        
        city_counts = df['city'].value_counts().reset_index()
        city_counts.columns = ['city', 'count']
        
        fig = px.bar(
            city_counts,
            x='city',
            y='count',
            color='city',
            text='count',
            title='各城市岗位数量分布',
            labels={'city': '城市', 'count': '岗位数量'}
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("岗位类别分布")
        df['category'] = df['post'].apply(classify_job_title)
        category_counts = df['category'].value_counts().reset_index()
        category_counts.columns = ['category', 'count']
        
        fig = px.pie(
            category_counts,
            values='count',
            names='category',
            title='岗位类别占比'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.subheader("薪资分布情况")
        
        df['salary_range'] = pd.cut(
            df['salary'],
            bins=[0, 1, 1.5, 2, 2.5, 3, 10],
            labels=['0-1万', '1-1.5万', '1.5-2万', '2-2.5万', '2.5-3万', '3万以上']
        )
        
        salary_range_counts = df['salary_range'].value_counts().sort_index().reset_index()
        salary_range_counts.columns = ['salary_range', 'count']
        
        fig = px.bar(
            salary_range_counts,
            x='salary_range',
            y='count',
            color='count',
            text='count',
            title='薪资区间分布',
            labels={'salary_range': '薪资区间', 'count': '岗位数量'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("薪资箱线图")
        fig = px.box(
            df,
            y='salary',
            title='薪资分布箱线图',
            labels={'salary': '薪资 (万/月)'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("薪资描述性统计")
        st.dataframe(df['salary'].describe().round(2))
    
    with tab3:
        st.subheader("各城市薪资对比")
        
        city_salary_stats = df.groupby('city')['salary'].agg([
            'count', 'mean', 'median', 'min', 'max'
        ]).round(2).reset_index()
        city_salary_stats.columns = ['城市', '岗位数', '平均薪资', '中位数薪资', '最低薪资', '最高薪资']
        
        st.dataframe(city_salary_stats, use_container_width=True)
        
        fig = px.box(
            df,
            x='city',
            y='salary',
            color='city',
            title='各城市薪资分布对比',
            labels={'city': '城市', 'salary': '薪资 (万/月)'}
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        city_mean_salary = df.groupby('city')['salary'].mean().sort_values(ascending=False).reset_index()
        
        fig = px.bar(
            city_mean_salary,
            x='city',
            y='salary',
            color='city',
            text_auto='.2f',
            title='各城市平均薪资对比',
            labels={'city': '城市', 'salary': '平均薪资 (万/月)'}
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

def render_skill_analysis():
    st.header("💡 技能分析")
    
    df = load_salary_data()
    counter = load_skill_counter()
    
    if df.empty and not counter:
        st.warning("暂无技能数据")
        return
    
    tab1, tab2 = st.tabs(["技能词频统计", "技能关联分析"])
    
    with tab1:
        st.subheader("技能词频统计")
        
        if counter:
            df['skills'] = df['post'].apply(extract_skills)
            all_skills = []
            for skills in df['skills']:
                all_skills.extend(skills)
            
            skill_counter = Counter(all_skills)
            
            skill_df = pd.DataFrame(
                skill_counter.most_common(20),
                columns=['skill', 'count']
            )
            
            fig = px.bar(
                skill_df,
                x='skill',
                y='count',
                color='count',
                text='count',
                title='Top 20 技能词频统计',
                labels={'skill': '技能', 'count': '出现次数'}
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("词云展示")
            fig = px.treemap(
                skill_df,
                path=['skill'],
                values='count',
                color='count',
                title='技能词云 (树状图)'
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("暂无详细的技能统计数据")
    
    with tab2:
        st.subheader("技能关联分析")
        
        df['skills'] = df['post'].apply(extract_skills)
        
        skill_pairs = []
        for skills in df['skills']:
            if len(skills) >= 2:
                for pair in combinations(skills, 2):
                    skill_pairs.append(tuple(sorted(pair)))
        
        pair_counter = Counter(skill_pairs)
        
        if pair_counter:
            pairs_df = pd.DataFrame(
                pair_counter.most_common(15),
                columns=['pair', 'count']
            )
            pairs_df['skill1'] = pairs_df['pair'].apply(lambda x: x[0])
            pairs_df['skill2'] = pairs_df['pair'].apply(lambda x: x[1])
            
            fig = px.bar(
                pairs_df,
                x=pairs_df['pair'].apply(lambda x: f"{x[0]} & {x[1]}"),
                y='count',
                color='count',
                text='count',
                title='技能组合出现频率 Top 15',
                labels={'x': '技能组合', 'count': '出现次数'}
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("技能网络关系图")
            
            nodes = set()
            for skills in df['skills']:
                nodes.update(skills)
            
            nodes = list(nodes)
            
            if len(nodes) >= 2:
                import networkx as nx
                from sklearn.preprocessing import MinMaxScaler
                
                G = nx.Graph()
                
                for skill in nodes:
                    G.add_node(skill)
                
                for pair, count in pair_counter.items():
                    G.add_edge(pair[0], pair[1], weight=count)
                
                pos = nx.spring_layout(G, k=0.5, iterations=50)
                
                edge_x = []
                edge_y = []
                edge_weights = []
                
                for edge in G.edges(data=True):
                    x0, y0 = pos[edge[0]]
                    x1, y1 = pos[edge[1]]
                    edge_x.extend([x0, x1, None])
                    edge_y.extend([y0, y1, None])
                    edge_weights.append(edge[2].get('weight', 1))
                
                node_x = []
                node_y = []
                node_text = []
                node_size = []
                
                for node in G.nodes():
                    x, y = pos[node]
                    node_x.append(x)
                    node_y.append(y)
                    node_text.append(node)
                    node_size.append(skill_counter.get(node, 1) * 5)
                
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=edge_x, y=edge_y,
                    line=dict(width=1, color='#888'),
                    hoverinfo='none',
                    mode='lines'
                ))
                
                fig.add_trace(go.Scatter(
                    x=node_x, y=node_y,
                    mode='markers+text',
                    hoverinfo='text',
                    text=node_text,
                    textposition="top center",
                    marker=dict(
                        showscale=True,
                        colorscale='Viridis',
                        reversescale=True,
                        size=node_size,
                        colorbar=dict(
                            thickness=15,
                            title='技能重要性',
                            xanchor='left',
                            titleside='right'
                        ),
                        line_width=2
                    )
                ))
                
                fig.update_layout(
                    title='技能网络关系图',
                    showlegend=False,
                    hovermode='closest',
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
                )
                
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("暂无足够的技能关联数据")

def render_job_classification():
    st.header("🏷️ 职位归类分析")
    
    df = load_salary_data()
    
    if df.empty:
        st.warning("暂无数据")
        return
    
    df['category'] = df['post'].apply(classify_job_title)
    
    tab1, tab2 = st.tabs(["职位类别占比", "高薪职位分析"])
    
    with tab1:
        st.subheader("职位类别分布")
        
        category_counts = df['category'].value_counts().reset_index()
        category_counts.columns = ['category', 'count']
        
        fig = px.pie(
            category_counts,
            values='count',
            names='category',
            title='职位类别占比',
            hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)
        
        category_df = pd.DataFrame({
            '类别': category_counts['category'],
            '数量': category_counts['count'],
            '占比': (category_counts['count'] / category_counts['count'].sum() * 100).round(1).astype(str) + '%'
        })
        st.dataframe(category_df, use_container_width=True)
    
    with tab2:
        st.subheader("高薪职位分析")
        
        salary_threshold = st.slider(
            "高薪薪资阈值 (万/月)",
            min_value=1.0,
            max_value=5.0,
            value=2.0,
            step=0.1
        )
        
        high_salary_df = df[df['salary'] >= salary_threshold]
        
        if high_salary_df.empty:
            st.info(f"没有找到薪资 >= {salary_threshold} 万/月的职位")
            return
        
        high_salary_category = high_salary_df['category'].value_counts().reset_index()
        high_salary_category.columns = ['category', 'count']
        
        fig = px.bar(
            high_salary_category,
            x='category',
            y='count',
            color='count',
            text='count',
            title=f'薪资 >= {salary_threshold}万/月 的职位类别分布',
            labels={'category': '职位类别', 'count': '数量'}
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        
        category_salary = df.groupby('category')['salary'].agg([
            'count', 'mean', 'median'
        ]).sort_values('mean', ascending=False).round(2).reset_index()
        category_salary.columns = ['职位类别', '岗位数量', '平均薪资', '中位数薪资']
        
        st.subheader("各类别薪资排名")
        st.dataframe(category_salary, use_container_width=True)
        
        fig = px.bar(
            category_salary,
            x='职位类别',
            y='平均薪资',
            color='平均薪资',
            text_auto='.2f',
            title='各类别平均薪资排名',
            labels={'职位类别': '职位类别', '平均薪资': '平均薪资 (万/月)'}
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader(f"高薪职位 Top 10 (薪资 >= {salary_threshold}万/月)")
        top_high_salary = high_salary_df.nlargest(10, 'salary')[
            ['post', 'salary', 'city', 'locate']
        ].rename(columns={
            'post': '职位名称',
            'salary': '薪资 (万/月)',
            'city': '城市',
            'locate': '具体地区'
        })
        st.dataframe(top_high_salary, use_container_width=True)

def render_salary_prediction():
    st.header("💰 薪资预测")
    
    df = load_salary_data()
    
    if df.empty:
        st.warning("暂无数据，无法进行预测")
        return
    
    df['category'] = df['post'].apply(classify_job_title)
    
    tab1, tab2 = st.tabs(["薪资预测", "历史数据分析"])
    
    with tab1:
        st.subheader("线性回归薪资预测模型")
        
        col1, col2 = st.columns(2)
        
        with col1:
            selected_city = st.selectbox(
                "选择城市",
                CITY_NAMES + ['异地']
            )
        
        with col2:
            selected_category = st.selectbox(
                "选择职位类别",
                sorted(df['category'].unique())
            )
        
        st.markdown("### 选择具备的技能 (可多选)")
        available_skills = ['Python', 'Java', 'Go', 'C++', 'JavaScript',
                            'Django', 'Flask', 'SpringBoot',
                            'MySQL', 'MongoDB', 'Redis',
                            'Linux', 'Docker', 'Kubernetes',
                            '机器学习', '深度学习', '人工智能',
                            '爬虫', '测试', '运维']
        
        selected_skills = st.multiselect(
            "技能",
            available_skills,
            default=['Python']
        )
        
        if st.button("开始预测", type="primary"):
            with st.spinner("正在训练模型并进行预测..."):
                try:
                    X = df[['city', 'category']].copy()
                    y = df['salary']
                    
                    preprocessor = ColumnTransformer(
                        transformers=[
                            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), 
                             ['city', 'category'])
                        ])
                    
                    model = Pipeline(steps=[
                        ('preprocessor', preprocessor),
                        ('regressor', LinearRegression())
                    ])
                    
                    model.fit(X, y)
                    
                    input_df = pd.DataFrame({
                        'city': [selected_city],
                        'category': [selected_category]
                    })
                    
                    predicted_salary = model.predict(input_df)[0]
                    
                    skill_bonus = 0
                    if '机器学习' in selected_skills or '深度学习' in selected_skills or '人工智能' in selected_skills:
                        skill_bonus += 0.3
                    if 'Kubernetes' in selected_skills or 'Docker' in selected_skills:
                        skill_bonus += 0.2
                    if 'Go' in selected_skills or 'Rust' in selected_skills:
                        skill_bonus += 0.15
                    if len(selected_skills) >= 5:
                        skill_bonus += 0.2
                    
                    final_prediction = round(predicted_salary + skill_bonus, 2)
                    
                    st.success(f"预测薪资: **{final_prediction} 万/月**")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("基础预测", f"{round(predicted_salary, 2)} 万/月")
                    with col2:
                        st.metric("技能加成", f"+{round(skill_bonus, 2)} 万/月")
                    with col3:
                        st.metric("最终预测", f"{final_prediction} 万/月", 
                                  delta=f"+{round(skill_bonus, 2)}")
                    
                    city_avg = df[df['city'] == selected_city]['salary'].mean()
                    category_avg = df[df['category'] == selected_category]['salary'].mean()
                    
                    st.markdown("### 参考数据")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric(f"{selected_city} 平均薪资", f"{round(city_avg, 2)} 万/月")
                    with col2:
                        st.metric(f"{selected_category} 平均薪资", f"{round(category_avg, 2)} 万/月")
                    
                except Exception as e:
                    st.error(f"预测出错: {str(e)}")
    
    with tab2:
        st.subheader("历史数据分析")
        
        city_category_salary = df.groupby(['city', 'category'])['salary'].agg([
            'mean', 'count'
        ]).round(2).reset_index()
        city_category_salary.columns = ['城市', '职位类别', '平均薪资', '岗位数量']
        
        st.dataframe(city_category_salary, use_container_width=True)
        
        fig = px.scatter(
            city_category_salary,
            x='岗位数量',
            y='平均薪资',
            color='城市',
            size='岗位数量',
            hover_data=['职位类别'],
            title='各城市各类别薪资与岗位数量关系',
            labels={'岗位数量': '岗位数量', '平均薪资': '平均薪资 (万/月)'}
        )
        st.plotly_chart(fig, use_container_width=True)
        
        st.subheader("薪资趋势")
        
        df['skills'] = df['post'].apply(extract_skills)
        
        skill_salary = {}
        for skill in available_skills:
            skill_df = df[df['skills'].apply(lambda x: skill in x)]
            if len(skill_df) > 0:
                skill_salary[skill] = skill_df['salary'].mean()
        
        if skill_salary:
            skill_salary_df = pd.DataFrame({
                'skill': list(skill_salary.keys()),
                'avg_salary': list(skill_salary.values())
            }).sort_values('avg_salary', ascending=False)
            
            fig = px.bar(
                skill_salary_df,
                x='skill',
                y='avg_salary',
                color='avg_salary',
                text_auto='.2f',
                title='各技能平均薪资排名',
                labels={'skill': '技能', 'avg_salary': '平均薪资 (万/月)'}
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)

def main():
    st.set_page_config(
        page_title="招聘信息分析系统",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("📊 招聘信息分析系统")
    st.markdown("---")
    
    with st.sidebar:
        st.header("导航菜单")
        page = st.radio(
            "选择功能模块",
            ["🏠 首页", "🔍 爬虫控制", "📊 数据分析", "💡 技能分析", "🏷️ 职位归类", "💰 薪资预测"]
        )
        
        st.markdown("---")
        st.markdown("### 数据状态")
        
        df = load_salary_data()
        if not df.empty:
            st.success(f"已加载 {len(df)} 条数据")
            st.info(f"数据涵盖 {df['city'].nunique()} 个城市")
        else:
            st.warning("暂无数据")
    
    if page == "🏠 首页":
        st.header("欢迎使用招聘信息分析系统")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            ### 🎯 系统功能
            - **爬虫控制**: 自定义关键词和城市爬取招聘数据
            - **数据分析**: 岗位分布、薪资分布、城市对比
            - **技能分析**: 技能词频、技能关联关系
            - **职位归类**: 职位类别占比、高薪职位分析
            - **薪资预测**: 基于线性回归的薪资预测
            """)
        
        with col2:
            st.markdown("""
            ### 📈 数据说明
            系统默认使用示例数据，您可以：
            1. 直接使用现有数据进行分析
            2. 通过爬虫控制模块获取最新数据
            3. 数据存储在 `data/` 目录下
            """)
        
        with col3:
            df = load_salary_data()
            if not df.empty:
                st.markdown("### 📊 当前数据概览")
                st.metric("总数据量", f"{len(df)} 条")
                st.metric("平均薪资", f"{round(df['salary'].mean(), 2)} 万/月")
                st.metric("城市数量", f"{df['city'].nunique()} 个")
            else:
                st.markdown("### ⚠️ 暂无数据")
                st.info("请先使用爬虫控制模块获取数据")
        
        st.markdown("---")
        st.subheader("快速开始")
        st.markdown("""
        1. 点击左侧 **「爬虫控制」** 配置爬取参数
        2. 或直接使用 **「数据分析」** 查看现有数据
        3. 进入 **「薪资预测」** 体验薪资预测模型
        """)
    
    elif page == "🔍 爬虫控制":
        render_spider_control()
    
    elif page == "📊 数据分析":
        render_data_analysis()
    
    elif page == "💡 技能分析":
        render_skill_analysis()
    
    elif page == "🏷️ 职位归类":
        render_job_classification()
    
    elif page == "💰 薪资预测":
        render_salary_prediction()

if __name__ == "__main__":
    main()
