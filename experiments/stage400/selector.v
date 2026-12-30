// One cap per accepted beat. stop and actions are sampled at beat 64.
module selector(input clk,input reset,input valid,output ready,
    input [5:0] cap,input stop,input [11:0] actions,
    output reg pending,input accept,output reg [1:0] bucket,output reg [2:0] action);
reg [5:0] count,lo,hi;
reg [11:0] sum;
assign ready=!pending || accept;
wire [5:0] low=cap<lo ? cap : lo;
wire [5:0] high=cap>hi ? cap : hi;
wire [11:0] total=sum+cap;
wire [1:0] choice=stop ? 0 : total<=512 ? 1 : high-low>=12 ? 2 : 3;
always @(posedge clk) begin
    if(reset) begin
        count<=0; lo<=32; hi<=0; sum<=0;
        pending<=0; bucket<=0; action<=0;
    end else begin
        if(accept) pending<=0;
        if(valid && ready) begin
            count<=count+1'b1;
            if(count==63) begin
                sum<=0; lo<=32; hi<=0;
                bucket<=choice; action<=actions[choice*3 +: 3]; pending<=1;
            end else begin
                sum<=total; lo<=low; hi<=high;
            end
        end
    end
end
endmodule
