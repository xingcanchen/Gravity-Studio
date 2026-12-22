import ctypes as ct,os
def process_memory():
    pdh=ct.windll.pdh
    query=ct.c_void_p()
    counter=ct.c_void_p()
    assert pdh.PdhOpenQueryW(None,0,ct.byref(query))==0
    path=rf'\GPU Process Memory(pid_{os.getpid()}_*)\Dedicated Usage'
    assert pdh.PdhAddEnglishCounterW(query,path,0,ct.byref(counter))==0
    pdh.PdhCollectQueryData(query)
    size,count=ct.c_uint(),ct.c_uint()
    get=pdh.PdhGetFormattedCounterArrayW
    get(counter,0x400,ct.byref(size),ct.byref(count),None)
    data=ct.create_string_buffer(size.value)
    result=get(counter,0x400,ct.byref(size),ct.byref(count),data)
    pdh.PdhCloseQuery(query)
    if result or not count.value:return -1
    return round(sum(ct.c_longlong.from_buffer(data,24*i+16).value for i in range(count.value))/2**20,2)

