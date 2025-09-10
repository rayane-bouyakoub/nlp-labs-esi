import re

# TODO Define other Regex here
mails = [
    (re.compile(r'([\w\.]+)@([\w]+)\.(\w+)'), '$1@$2.$3')
]

socials = [
    (re.compile(r'(facebook.com)/([a-zA-Z0-9._-]+)'), 'facebook:$2'),
    (re.compile(r'(twitter.com)/([a-zA-Z0-9._-]+)'), 'twitter:$2'),
    (re.compile(r'(youtube.com)/channel/([a-zA-Z0-9._-]+)'), 'youtube:$2'),
    (re.compile(r'(instagram.com)/([a-zA-Z0-9._-]+)'), 'instagram:$2'),
    (re.compile(r'(linkedin.com)/company/([a-zA-Z0-9._-]+)'), 'linkedin:$2')

]

tels = [
     (re.compile(r'[^0-9a-zA-Z]0?([1-9][1-9])[ .)-]*(\d\d)[ .-]*(\d\d)[ .-]*(\d\d)[^\d\\]'), '(0$1) $2 $3 $4'),
     (re.compile(r'[^0-9a-zA-Z]0?([1-9][1-9])[ .)-]*(\d\d)[ .-]*(\d\d)[ .-]*(\d\d *ou *)+(\d\d)[^\d\\]'), '(0$1) $2 $3 $5'),
     (re.compile(r'[^0-9a-zA-Z]0(\d)[ .-]*([1-9][1-9])[ .]-*(\d\d)[ .-]*(\d\d)[ .-]*(\d\d)[^\d\\/]'),'(0$1$2) $3 $4 $5')
]   

