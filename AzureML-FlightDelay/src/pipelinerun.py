#!/usr/bin/env python
# coding: utf-8

# In[ ]:


get_ipython().system('import sys')
get_ipython().system('{sys.executable} -m pip install azureml-pipeline-core azureml-pipeline-steps')


# In[1]:


from azureml.core import Workspace, Experiment, Environment
from azureml.pipeline.core import Pipeline, PipelineData
from azureml.pipeline.steps import PythonScriptStep
from azureml.core.compute import ComputeTarget
from azureml.core.runconfig import RunConfiguration

print("✓ Imports successful")


# In[2]:


ws = Workspace.from_config()
print(f"✓ Connected to workspace: {ws.name}")


# In[3]:


compute_target = ComputeTarget(workspace=ws, name='shortinstance')
print(f"✓ Using compute: {compute_target.name}")


# In[4]:


# Get the curated environment
env = Environment.get(workspace=ws, name="AzureML-sklearn-1.0-ubuntu20.04-py38-cpu")

# Create run configuration
run_config = RunConfiguration()
run_config.environment = env

print(f"✓ Environment configured: {env.name}")


# In[5]:


cleaned_data_folder = PipelineData(
    name='cleaned_data',
    datastore=ws.get_default_datastore(),
    output_mode='mount'
)
print("✓ Intermediate data location defined")


# In[6]:


prepare_step = PythonScriptStep(
    name='Prepare Data',
    script_name='prepare_data.py',
    source_directory='./pipelineexample',
    arguments=['--output_folder', cleaned_data_folder],
    outputs=[cleaned_data_folder],
    compute_target=compute_target,
    runconfig=run_config,  # ✅ Use runconfig instead of environment
    allow_reuse=True
)
print("✓ Step 1 created: Data Preparation")


# In[7]:


l2_rates = [0.0, 0.2, 0.5, 1.0, 5.0, 10.0, 20.0]
training_steps = []

for l2 in l2_rates:
    train_step = PythonScriptStep(
        name=f'Train Model L2={l2}',
        script_name='train_model.py',
        source_directory='./pipelineexample',
        arguments=[
            '--input_folder', cleaned_data_folder,
            '--l2_rate', l2
        ],
        inputs=[cleaned_data_folder],
        compute_target=compute_target,
        runconfig=run_config,  # ✅ Use runconfig instead of environment
        allow_reuse=False
    )
    training_steps.append(train_step)

print(f"✓ Step 2 created: {len(training_steps)} training jobs")


# In[8]:


pipeline = Pipeline(
    workspace=ws,
    steps=[prepare_step] + training_steps,
    description='Flight delay prediction pipeline'
)
print("✓ Pipeline built")


# In[9]:


pipeline.validate()
print("Pipeline validated successfully")


# In[ ]:


experiment = Experiment(ws, 'flight-delay-pipeline')
pipeline_run = experiment.submit(
    pipeline,
    regenerate_outputs=False
)

print(f"✓ Pipeline submitted!")
print(f"   Experiment: {experiment.name}")
print(f"   Run ID: {pipeline_run.id}")
print(f"   Portal URL: {pipeline_run.get_portal_url()}")


# In[ ]:


pipeline_run.wait_for_completion(show_output=True)


# In[ ]:


from azureml.core import Run
import pandas as pd

children = list(pipeline_run.get_children())
results = []
for child_run in children:
    if 'Train Model' in child_run.name:
        metrics = child_run.get_metrics()
        results.append({
            'L2 Rate' : metrics.get('L2_Rate', 'N/A'),
            'Test R2' : metrics.get('test_r2', 'N/A'),
            'Test MSE' :metrics.get('test_mse', 'N/A'),
            'Overfitting Gap' : metrics.get('overfitting_gap', 'N/A'),
            'Status': child_run.status
        })
        df_results = pd.DataFrame(results)
df_results = df_results.sort_values('L2 Rate')

print("\n" + "="*60)
print("PIPELINE RESULTS:")
print("="*60)
print(df_results.to_string(index=False))

# Find best model
best_idx = df_results['Test R²'].idxmax()
best_model = df_results.loc[best_idx]

print("\n" + "="*60)
print("BEST MODEL:")
print("="*60)
print(f"L2 Rate: {best_model['L2 Rate']}")
print(f"Test R²: {best_model['Test R²']:.4f}")
print(f"Test MSE: {best_model['Test MSE']:.4f}")
print(f"Overfitting Gap: {best_model['Overfitting Gap']:.4f}")
print("="*60)


# In[ ]:


from azureml.core import Model

print("\nRegistered Models in Workspace:")
print("="*60)
for model in Model.list(ws, name='flight-delay-predictor'):
    print(f"Name: {model.name}")
    print(f"Version: {model.version}")
    print(f"Tags: {model.tags}")
    print("-"*60)

