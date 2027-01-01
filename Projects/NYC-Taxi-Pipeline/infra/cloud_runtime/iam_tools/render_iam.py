#!/usr/bin/env python3
"""Offline C4 IAM candidate generator; no AWS requests or writes."""
import argparse
import copy
import json
from pathlib import Path
import re

ACCOUNT = '438336772967'
REGION = 'eu-central-1'
VPC = 'vpc-0c9ec662214c94fca'
PROJECT = 'nyc-v2-cloud-runtime'
BUCKET = 'arn:aws:s3:::nyc-v2-raw-438336772967-eu-central-1-an'
ROLE = f'arn:aws:iam::{ACCOUNT}:role/'
POLICY = f'arn:aws:iam::{ACCOUNT}:policy/'
PROFILE = f'arn:aws:iam::{ACCOUNT}:instance-profile/NYCV2EC2SourceProfile'
EC2 = f'arn:aws:ec2:{REGION}:{ACCOUNT}:'
SCHED = f'arn:aws:scheduler:{REGION}:{ACCOUNT}:'
LAMBDA = f'arn:aws:lambda:{REGION}:{ACCOUNT}:function:nyc-v2-runtime-watchdog'
LOG = f'arn:aws:logs:{REGION}:{ACCOUNT}:log-group:/aws/lambda/nyc-v2-runtime-watchdog'
EVENT = f'arn:aws:events:{REGION}:{ACCOUNT}:rule/nyc-v2-runtime-watchdog'
TOPIC = f'arn:aws:sns:{REGION}:{ACCOUNT}:nyc-v2-runtime-watchdog'
ALARM = f'arn:aws:cloudwatch:{REGION}:{ACCOUNT}:alarm:nyc-v2-runtime-watchdog'
GROUP = SCHED + 'schedule-group/nyc-v2-cloud-runtime'
SCHEDULE = SCHED + 'schedule/nyc-v2-cloud-runtime/nyc-v2-runtime-wake'
HBEAT = BUCKET + '/cloud-runtime/health/heartbeat.json'
SSM = 'arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore'
DEPLOY = 'NYCV2CloudRuntimeDeployRole'
ROLES = {'NYCV2EC2SourceRole':'NYCV2EC2SourceBoundary', 'NYCV2CloudWakeRole':'NYCV2CloudWakeBoundary', 'nyc-v2-runtime-watchdog':'NYCV2CloudWatchdogBoundary'}
SESSIONS = {'NYCV2RuntimeRole':['nyc-v2-ec2-runtime'], 'NYCV2TerraformDeployRole':['nyc-v2-ec2-deploy','nyc-v2-ec2-terraform']}
REG = {'StringEquals': {'aws:RequestedRegion': REGION}}
REQUEST_TAG = {'aws:RequestTag/Project': PROJECT, 'aws:RequestTag/Lifecycle':'persistent-runtime'}
OWN = {'StringEquals': {'aws:ResourceTag/Project': PROJECT, 'aws:ResourceTag/Lifecycle':'persistent-runtime', 'aws:RequestedRegion':REGION}}


def allow(actions, resources, condition=None):
    s={'Effect':'Allow','Action':actions,'Resource':resources}
    if condition: s['Condition']=condition
    return s


def doc(statements):
    return {'Version':'2012-10-17','Statement':statements}


def state(prefix, workspace=False):
    key=f'terraform-state/{prefix}/terraform.tfstate'
    prefixes=[f'terraform-state/{prefix}/', key, key+'.tflock']
    if workspace: prefixes.append(f'terraform-state/{prefix}/workspaces/')
    return [allow('s3:GetBucketLocation',BUCKET), allow('s3:ListBucket',BUCKET,{'StringEquals':{'s3:prefix':prefixes}}), allow(['s3:GetObject','s3:PutObject'],BUCKET+'/'+key), allow(['s3:GetObject','s3:PutObject','s3:DeleteObject'],BUCKET+'/'+key+'.tflock')]


def boundaries():
    # Snapshot of AmazonSSMManagedInstanceCore v2 (the attached AWS-managed
    # policy is still required; an AWS update cannot extend this boundary).
    ssm_actions=['ssm:'+v for v in ('DescribeAssociation','GetDeployablePatchSnapshotForInstance','GetDocument','DescribeDocument','GetManifest','GetParameter','GetParameters','ListAssociations','ListInstanceAssociations','PutInventory','PutComplianceItems','PutConfigurePackageResult','UpdateAssociationStatus','UpdateInstanceAssociationStatus','UpdateInstanceInformation')]
    messages=['ssmmessages:'+v for v in ('CreateControlChannel','CreateDataChannel','OpenControlChannel','OpenDataChannel')]+['ec2messages:'+v for v in ('AcknowledgeMessage','DeleteMessage','FailMessage','GetEndpoint','GetMessages','SendReply')]
    source=state('redshift-serverless')+[allow('sts:AssumeRole',ROLE+r,{'StringEquals':{'sts:RoleSessionName':names}}) for r,names in SESSIONS.items()]+[allow('s3:PutObject',HBEAT,{'StringEquals':{'s3:x-amz-server-side-encryption':'AES256'}}),allow(ssm_actions+messages,'*',REG)]
    wake=[allow('ec2:StartInstances',EC2+'instance/*',OWN)]
    watchdog=[allow('ec2:DescribeInstances','*',REG),allow('s3:GetObject',HBEAT),allow('cloudwatch:PutMetricData','*',{'StringEquals':{'cloudwatch:namespace':'NYCV2/CloudRuntime','aws:RequestedRegion':REGION}}),allow(['logs:CreateLogStream','logs:PutLogEvents'],LOG+':*')]
    return {ROLES['NYCV2EC2SourceRole']:doc(source),ROLES['NYCV2CloudWakeRole']:doc(wake),ROLES['nyc-v2-runtime-watchdog']:doc(watchdog)}


def plan_policy():
    # Read-only inventory and state/lock access. Empty backend init can write
    # an empty default state; it does not provision compute.
    return doc(state('cloud-runtime',True)+[
        allow(['ec2:DescribeImages','ec2:DescribeSubnets','ec2:DescribeVpcs','ec2:DescribeInstances','ec2:DescribeInstanceAttribute','ec2:DescribeInstanceTypes','ec2:DescribeVolumes','ec2:DescribeVolumeAttribute','ec2:DescribeSecurityGroups','ec2:DescribeSecurityGroupRules','ec2:DescribeNetworkInterfaces','ec2:DescribeTags','ec2:DescribeAvailabilityZones','ec2:DescribeIamInstanceProfileAssociations','ec2:DescribeInstanceStatus','ec2:DescribeAddresses','ec2:DescribeAddressesAttribute'], '*',REG),
        allow(['iam:GetRole','iam:ListRolePolicies','iam:GetRolePolicy','iam:ListAttachedRolePolicies','iam:ListRoleTags','iam:ListInstanceProfilesForRole'],[ROLE+r for r in ROLES]),
        allow(['iam:GetInstanceProfile','iam:ListInstanceProfileTags'],PROFILE),
        allow(['iam:GetPolicy','iam:GetPolicyVersion'],[POLICY+p for p in ROLES.values()]+[SSM]),
        allow('scheduler:GetSchedule',SCHEDULE),allow(['scheduler:GetScheduleGroup','scheduler:ListTagsForResource'],GROUP),
        allow(['lambda:GetFunction','lambda:GetFunctionConfiguration','lambda:GetFunctionConcurrency','lambda:GetFunctionEventInvokeConfig','lambda:GetPolicy','lambda:ListTags','lambda:ListVersionsByFunction','lambda:GetFunctionCodeSigningConfig'],LAMBDA),
        allow(['logs:DescribeLogGroups','cloudwatch:DescribeAlarms'],'*',REG),
        allow('logs:ListTagsForResource',LOG),allow('logs:ListTagsLogGroup',LOG+':*'),
        allow(['events:DescribeRule','events:ListTargetsByRule','events:ListTagsForResource'],EVENT),
        allow(['sns:GetTopicAttributes','sns:ListSubscriptionsByTopic','sns:ListTagsForResource'],TOPIC),
        allow('sns:GetSubscriptionAttributes',TOPIC),allow('cloudwatch:ListTagsForResource',ALARM)])


def apply_iam_policy():
    statements=[]
    for r,b in ROLES.items():
        statements.append(allow('iam:CreateRole',ROLE+r,{'StringEquals':{'iam:PermissionsBoundary':POLICY+b}}))
    statements += [allow(['iam:PutRolePolicy','iam:TagRole'],[ROLE+r for r in ROLES]),
        allow('iam:AttachRolePolicy',ROLE+'NYCV2EC2SourceRole',{'ArnEquals':{'iam:PolicyARN':SSM}}),
        allow(['iam:CreateInstanceProfile','iam:AddRoleToInstanceProfile','iam:TagInstanceProfile'],PROFILE)]
    for r,service in [('NYCV2EC2SourceRole','ec2.amazonaws.com'),('NYCV2CloudWakeRole','scheduler.amazonaws.com'),('nyc-v2-runtime-watchdog','lambda.amazonaws.com')]:
        statements.append(allow('iam:PassRole',ROLE+r,{'StringEquals':{'iam:PassedToService':service}}))
    return doc(statements)


def apply_ec2_policy(ami,subnet):
    create={'StringEquals':{**REQUEST_TAG,'aws:RequestedRegion':REGION}}
    instance={'StringEquals':{**REQUEST_TAG,'aws:RequestedRegion':REGION,'ec2:InstanceType':'m7a.xlarge','ec2:MetadataHttpTokens':'required'}}
    def volume(size, tagged):
        return {'StringEquals':{**(REQUEST_TAG if tagged else {}),'aws:RequestedRegion':REGION,'ec2:VolumeType':'gp3'},'Bool':{'ec2:Encrypted':'true'},'NumericEquals':{'ec2:VolumeSize':str(size)}}
    statements=[
        allow('ec2:RunInstances',[f'arn:aws:ec2:{REGION}::image/{ami}',EC2+'subnet/'+subnet,EC2+'network-interface/*'],REG),
        allow('ec2:RunInstances',EC2+'security-group/*',OWN),
        allow('ec2:RunInstances',EC2+'instance/*',instance),
        allow('ec2:RunInstances',EC2+'volume/*',volume(25,False)),
        allow('ec2:CreateVolume',EC2+'volume/*',volume(15,True)),
        allow('ec2:CreateSecurityGroup',EC2+'vpc/'+VPC,REG),
        allow('ec2:CreateSecurityGroup',EC2+'security-group/*',create),
        allow('ec2:CreateTags',[EC2+'instance/*',EC2+'volume/*',EC2+'security-group/*'],{'StringEquals':{**REQUEST_TAG,'aws:RequestedRegion':REGION,'ec2:CreateAction':['RunInstances','CreateVolume','CreateSecurityGroup']}}),
        allow(['ec2:AuthorizeSecurityGroupEgress','ec2:RevokeSecurityGroupEgress'],EC2+'security-group/*',OWN),
        allow('ec2:AttachVolume',[EC2+'instance/*',EC2+'volume/*'],OWN),
        # Allocate only the dedicated, tagged regional runtime EIP.
        allow('ec2:AllocateAddress',EC2+'elastic-ip/*',{'StringEquals':{**REQUEST_TAG,'aws:RequestTag/Name':'nyc-v2-runtime-eip','aws:RequestedRegion':REGION}}),
        allow('ec2:CreateTags',EC2+'elastic-ip/*',{'StringEquals':{**REQUEST_TAG,'aws:RequestTag/Name':'nyc-v2-runtime-eip','aws:RequestedRegion':REGION,'ec2:CreateAction':'AllocateAddress'}}),
        # Association is authorized for the exact resource types used by the
        # reviewed instance-ID request; both must carry the dedicated names.
        allow('ec2:AssociateAddress',EC2+'elastic-ip/*',{'StringEquals':{**OWN['StringEquals'],'aws:ResourceTag/Name':'nyc-v2-runtime-eip'}}),
        allow('ec2:AssociateAddress',EC2+'instance/*',{'StringEquals':{**OWN['StringEquals'],'aws:ResourceTag/Name':'nyc-v2-runtime'}}),
        # Emergency stop of the tagged instance; no termination or volume deletion.
        allow('ec2:StopInstances',EC2+'instance/*',OWN),
        allow('scheduler:CreateScheduleGroup',GROUP),allow('scheduler:TagResource',GROUP),allow('scheduler:CreateSchedule',SCHEDULE),
    ]
    return doc(statements)


def apply_watchdog_policy(alert_email):
    return doc([
        allow(['logs:CreateLogGroup','logs:PutRetentionPolicy'],[LOG,LOG+':*']),
        allow(['lambda:CreateFunction','lambda:PutFunctionConcurrency','lambda:PutFunctionEventInvokeConfig'],LAMBDA),
        allow('lambda:AddPermission',LAMBDA,{'StringEquals':{'lambda:Principal':'events.amazonaws.com'}}),
        allow('events:PutRule',EVENT),allow('events:PutTargets',EVENT,{'ForAllValues:ArnEquals':{'events:TargetArn':LAMBDA},'Null':{'events:TargetArn':'false'}}),
        allow('sns:CreateTopic',TOPIC),allow('sns:SetTopicAttributes',TOPIC),allow('sns:Subscribe',TOPIC,{'StringEquals':{'sns:Protocol':'email','sns:Endpoint':alert_email}}),
        allow('cloudwatch:PutMetricAlarm',ALARM)
    ])


def trust(principal,session_names):
    return doc([{'Effect':'Allow','Principal':{'AWS':principal},'Action':'sts:AssumeRole','Condition':{'StringEquals':{'sts:RoleSessionName':session_names}}}])


def render(ami,subnet,alert_email):
    if not re.fullmatch(r'ami-[0-9a-f]{8,17}',ami) or not re.fullmatch(r'subnet-[0-9a-f]{8,17}',subnet):
        raise ValueError('Exact reviewed AMI and subnet IDs required')
    if not re.fullmatch(r'[^@\s]+@[^@\s]+\.[^@\s]+',alert_email):
        raise ValueError('Exact reviewed alert email required')
    result=boundaries()
    result.update({'NYCV2CloudRuntimePlan':plan_policy(),'NYCV2CloudRuntimeApplyIAM':apply_iam_policy(),'NYCV2CloudRuntimeApplyEC2':apply_ec2_policy(ami,subnet),'NYCV2CloudRuntimeApplyWatchdog':apply_watchdog_policy(alert_email),'deploy-trust':trust(f'arn:aws:iam::{ACCOUNT}:user/nyc-v2-dev','nyc-v2-cloud-admin')})
    for name,p in result.items():
        if name!='deploy-trust' and len(json.dumps(p,separators=(',',':'))) > 6144:
            raise ValueError('Managed policy too large: '+name)
    return result


def extend_trust(role_data,source_data):
    role=role_data['Role'];source=source_data['Role']
    if role['RoleName'] not in SESSIONS or role['Arn']!=ROLE+role['RoleName']:
        raise ValueError('Unexpected role')
    if source['Arn']!=ROLE+'NYCV2EC2SourceRole' or source['PermissionsBoundary']['PermissionsBoundaryArn']!=POLICY+ROLES['NYCV2EC2SourceRole']:
        raise ValueError('Source role ARN/boundary mismatch')
    source_trust=source['AssumeRolePolicyDocument']['Statement']
    if source_trust != [{'Effect':'Allow','Principal':{'Service':'ec2.amazonaws.com'},'Action':'sts:AssumeRole'}]:
        raise ValueError('Unexpected EC2 source trust; stop for review')
    original=role['AssumeRolePolicyDocument']; candidate=copy.deepcopy(original)
    if any(s.get('Sid')=='AllowNYCV2EC2Source' or source['Arn'] in json.dumps(s) for s in original['Statement']):
        raise ValueError('EC2 trust already present; review rather than overwrite')
    entry=trust(source['Arn'],SESSIONS[role['RoleName']])['Statement'][0]
    candidate['Statement'].append({'Sid':'AllowNYCV2EC2Source',**entry})
    return original,candidate


def extend_b5(policy_data,role_data):
    role=role_data['Role'];name='NYCV2TerraformDeployRole'
    if role['Arn']!=ROLE+name or policy_data['RoleName']!=name or policy_data['PolicyName']!='NYCV2B5DeployAuthorization' or not re.fullmatch(r'AROA[A-Z0-9]+',role['RoleId']):
        raise ValueError('Unexpected B5 role/policy identity')
    original=policy_data['PolicyDocument'];candidate=copy.deepcopy(original)
    sid='MachineCannotCreateOrRetagPermanentJournal'
    expected={'Sid':sid,'Effect':'Deny','Action':['dynamodb:CreateTable','dynamodb:TagResource'],'Resource':f'arn:aws:dynamodb:{REGION}:{ACCOUNT}:table/nyc-v2-execution-journal','Condition':{'StringEquals':{'aws:SourceIdentity':'CN=nyc-v2-airflow-worker'}}}
    if expected not in original['Statement'] or any(s.get('Sid')=='EC2MachineCannotCreateOrRetagPermanentJournal' for s in original['Statement']):
        raise ValueError('B5 guard drift or existing EC2 guard')
    new=copy.deepcopy(expected);new['Sid']='EC2MachineCannotCreateOrRetagPermanentJournal';new['Condition']={'StringEquals':{'aws:userid':[role['RoleId']+':'+s for s in SESSIONS[name]]}}
    candidate['Statement'].append(new)
    return original,candidate


def write_new(out,objects):
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name,data in objects.items():
        path=out/(name+'.json')
        with path.open('x') as f: json.dump(data,f,indent=2);f.write('\n')
        path.chmod(0o600)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('policies');p.add_argument('--ami',required=True);p.add_argument('--subnet',required=True);p.add_argument('--alert-email',required=True);p.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('trust-delta');p.add_argument('--source',type=Path,required=True);p.add_argument('--runtime',type=Path,required=True);p.add_argument('--deploy',type=Path,required=True);p.add_argument('--b5',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    if a.command=='policies':write_new(a.out,render(a.ami,a.subnet,a.alert_email))
    else:
        read=lambda p:json.loads(p.read_text());source=read(a.source);runtime=read(a.runtime);deploy=read(a.deploy)
        rt0,rt1=extend_trust(runtime,source);dp0,dp1=extend_trust(deploy,source);b0,b1=extend_b5(read(a.b5),deploy)
        write_new(a.out,{'runtime-trust-before':rt0,'runtime-trust-after':rt1,'deploy-trust-before':dp0,'deploy-trust-after':dp1,'b5-before':b0,'b5-after':b1})
    print('Rendered offline; no AWS requests. Review all documents before authorization.')

if __name__=='__main__':main()
